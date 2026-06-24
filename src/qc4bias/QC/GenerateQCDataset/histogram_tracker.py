"""
Real-time DSC histogram tracking for a given architecture.

Roles:
  1. Memorize the empirical distribution of generated DSC values.
  2. Decide when the histogram is "sufficiently rich and balanced".
  3. Propose the next target_dsc to use for filling empty bins.
  4. Save/load state to resume an interrupted generation.
  5. Produce historical figures (waterfall, evolution curves).

Supports multi-class tracking: maintains independent histograms for each
tracked class index.  ``is_balanced()`` requires ALL tracked classes to be
balanced; ``next_target_dsc()`` returns a target for the *least-balanced*
class.
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')   # no display
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import LinearSegmentedColormap
from typing import Sequence


class HistogramTracker:
    """
    Tracks DSC histograms for one or more segmentation classes.

    When *tracked_classes* contains a single entry the behaviour is identical
    to the legacy single-class tracker.  With multiple entries an independent
    histogram is maintained per class and the balancing / target-selection
    logic considers all of them jointly.

    Parameters
    ----------
    n_bins : int
        Number of bins for [0, 1].
    min_count_per_bin : int
        Minimum number of samples per bin to consider it "filled".
    min_bin_coverage : float
        Minimum fraction of filled bins (0.0 to 1.0) to trigger stopping.
    target_n_masks : int
        Total target number of masks.
    primary_class : int
        Index of the primary tracked class (used for backward compat and
        for per-image bin tracking).
    tracked_classes : list[int] or None
        All class indices to track.  Defaults to ``[primary_class]``.
    """

    def __init__(
        self,
        n_bins: int = 20,
        min_count_per_bin: int = 2_000,
        min_bin_coverage: float = 0.80,
        target_n_masks: int = 100_000,
        primary_class: int = 1,
        tracked_classes: list[int] | None = None,
    ):
        self.n_bins             = n_bins
        self.min_count_per_bin  = min_count_per_bin
        self.min_bin_coverage   = min_bin_coverage
        self.target_n_masks     = target_n_masks
        self.primary_class      = primary_class
        self.tracked_classes    = tracked_classes or [primary_class]

        # Per-class cumulative histograms  {class_idx: np.ndarray}
        self.counts_per_class: dict[int, np.ndarray] = {
            cls: np.zeros(n_bins, dtype=np.int64) for cls in self.tracked_classes
        }

        self.total     = 0   # all saved masks
        self.bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

        # Per-image tracking: for each image_path, set of already saved bins.
        # Allows building a minimal DF (one entry per (image, bin)).
        self.image_bin_coverage: dict[str, set[int]] = {}

        # History: one entry per batch recorded via record_batch()
        self.history: list[dict] = []

    # -- Backward-compat property: self.counts -> primary class counts --------
    @property
    def counts(self) -> np.ndarray:
        return self.counts_per_class[self.primary_class]

    @counts.setter
    def counts(self, value: np.ndarray):
        self.counts_per_class[self.primary_class] = value

    # -- Update ----------------------------------------------------------------

    def dsc_to_bin(self, dsc: float) -> int:
        """Convert a DSC value to a bin index."""
        return int(np.clip(np.digitize([dsc], self.bin_edges[1:-1])[0], 0, self.n_bins - 1))

    def check_and_register_image_bins(
        self,
        image_paths: Sequence[str],
        dsc_values: Sequence[float],
    ) -> list[bool]:
        """
        For each (image, DSC) pair, check if the corresponding bin is new
        for that image. Register new pairs and return a boolean mask.

        Returns
        -------
        is_new : list[bool]
            True  -> this (image, bin) pair is new -> should feed the minimal DF.
            False -> already saved for this bin and image.
        """
        is_new = []
        for img_path, dsc in zip(image_paths, dsc_values):
            bin_idx = self.dsc_to_bin(dsc)
            if img_path not in self.image_bin_coverage:
                self.image_bin_coverage[img_path] = set()
            if bin_idx not in self.image_bin_coverage[img_path]:
                self.image_bin_coverage[img_path].add(bin_idx)
                is_new.append(True)
            else:
                is_new.append(False)
        return is_new

    def per_image_stats(self) -> tuple[int, float, int]:
        """
        Return (min_bins_per_image, avg_bins_per_image, n_images_tracked).
        min_bins_per_image = 0 if no image is tracked.
        """
        if not self.image_bin_coverage:
            return 0, 0.0, 0
        counts = [len(b) for b in self.image_bin_coverage.values()]
        return int(min(counts)), float(np.mean(counts)), len(counts)

    def n_image_bin_pairs(self) -> int:
        """Total number of registered (image, bin) pairs."""
        return sum(len(b) for b in self.image_bin_coverage.values())

    def update(self, dsc_values, class_idx: int | None = None) -> None:
        """
        Add DSC values to the cumulative histogram(s).

        Parameters
        ----------
        dsc_values : sequence of floats  **or**  dict[int, sequence of floats]
            - If a flat sequence: updates the histogram for *class_idx*
              (defaults to ``primary_class``).
            - If a dict mapping ``{class_index: [dsc, …]}``: updates each
              tracked class independently.  Keys not in ``tracked_classes``
              are silently ignored.
        class_idx : int or None
            Class index when *dsc_values* is a flat sequence.
        """
        if isinstance(dsc_values, dict):
            # Multi-class update
            n_total = 0
            for cls, vals in dsc_values.items():
                if cls not in self.counts_per_class:
                    continue
                arr = np.asarray(vals, dtype=np.float32)
                indices = np.clip(
                    np.digitize(arr, self.bin_edges[1:-1]),
                    0, self.n_bins - 1,
                )
                for idx in indices:
                    self.counts_per_class[cls][idx] += 1
                n_total = max(n_total, len(arr))
            self.total += n_total
        else:
            # Single-class update (backward compat)
            cls = class_idx if class_idx is not None else self.primary_class
            arr = np.asarray(dsc_values, dtype=np.float32)
            indices = np.clip(
                np.digitize(arr, self.bin_edges[1:-1]),
                0, self.n_bins - 1,
            )
            for idx in indices:
                self.counts_per_class[cls][idx] += 1
            self.total += len(arr)

    def record_batch(
        self,
        epoch: int,
        phase: str,
        target_dsc: float,
        n_new: int,
    ) -> None:
        """
        Record a snapshot of the current state in the history.
        Call after each batch (after update()).

        Parameters
        ----------
        epoch      : global epoch number
        phase      : 'target' | 'high' | 'sequence'
        target_dsc : target value used during this phase
        n_new      : number of masks added in this batch
        """
        n_filled = int((self.counts >= self.min_count_per_bin).sum())
        min_bins, avg_bins, n_imgs = self.per_image_stats()
        entry = {
            'epoch':              epoch,
            'phase':              phase,
            'target_dsc':         round(float(target_dsc), 3),
            'n_new':              n_new,
            'counts_snapshot':    self.counts.copy().tolist(),
            'total':              int(self.total),
            'balanced_count':     self.balanced_count(),
            'entropy':            round(self.histogram_entropy(), 4),
            'n_filled':           n_filled,
            'coverage':           round(n_filled / self.n_bins, 3),
            'n_image_bin_pairs':  self.n_image_bin_pairs(),
            'min_bins_per_image': min_bins,
            'avg_bins_per_image': round(avg_bins, 2),
            'n_images_tracked':   n_imgs,
        }
        # Multi-class snapshots
        if len(self.tracked_classes) > 1:
            entry['counts_per_class_snapshot'] = {
                str(cls): self.counts_per_class[cls].copy().tolist()
                for cls in self.tracked_classes
            }
            entry['coverage_per_class'] = {
                str(cls): round(cov, 3)
                for cls, cov in self.coverage_per_class().items()
            }
        self.history.append(entry)

    # -- Stopping criterion ----------------------------------------------------

    def balanced_count(self) -> int:
        """
        Size of the balanced per-image minimal DF.

        Each image contributes 'min_bins_per_image' entries (the bins it covers,
        limited to the minimum across all images). The resulting DF is balanced
        in the sense that each image is equally represented.

        balanced_count = min_bins_per_image x n_tracked_images

        If no image is tracked yet, fallback to the flat global histogram.
        """
        if self.image_bin_coverage:
            min_bins, _, n_imgs = self.per_image_stats()
            return min_bins * n_imgs
        # Fallback: flat global histogram
        valid = self.counts[1:]
        non_empty = valid[valid > 0]
        if len(non_empty) == 0:
            return 0
        return int(non_empty.min()) * len(non_empty)

    def histogram_entropy(self) -> float:
        """
        Normalized Shannon entropy of the DSC histogram (excluding BG bin).
        Equals 0 when all masks are in a single bin, 1 when uniformly distributed.
        """
        counts = self.counts[1:].astype(float)   # exclude BG
        total  = counts.sum()
        if total == 0:
            return 0.0
        probs   = counts / total
        probs   = probs[probs > 0]
        raw     = -float(np.sum(probs * np.log(probs)))
        max_ent = float(np.log(self.n_bins - 1))  # log(19) for 20 bins
        return raw / max_ent if max_ent > 0 else 0.0

    def is_balanced(self) -> bool:
        """
        Stop when at least min_bin_coverage fraction of bins are filled
        for ALL tracked classes.
        """
        for cls in self.tracked_classes:
            counts = self.counts_per_class[cls]
            n_filled = int((counts >= self.min_count_per_bin).sum())
            if (n_filled / self.n_bins) < self.min_bin_coverage:
                return False
        return True

    def coverage_per_class(self) -> dict[int, float]:
        """Return the bin coverage fraction for each tracked class."""
        return {
            cls: int((self.counts_per_class[cls] >= self.min_count_per_bin).sum()) / self.n_bins
            for cls in self.tracked_classes
        }

    def least_balanced_class(self) -> int:
        """Return the class index with the lowest bin coverage."""
        coverages = self.coverage_per_class()
        return min(coverages, key=coverages.get)

    # -- Adaptive next target_dsc selection ------------------------------------

    def target_bins_filled(self, target_dsc: float, n_neighbors: int = 1,
                            class_idx: int | None = None) -> bool:
        """
        Return True if the bin corresponding to target_dsc and its n_neighbors
        immediate neighbors are all filled (counts >= min_count_per_bin).

        When *class_idx* is None, checks the least-balanced class.
        """
        if class_idx is None:
            class_idx = self.least_balanced_class()
        counts = self.counts_per_class[class_idx]
        center_idx = int(np.clip(
            np.digitize([target_dsc], self.bin_edges[1:-1])[0],
            0, self.n_bins - 1
        ))
        lo = max(0, center_idx - n_neighbors)
        hi = min(self.n_bins, center_idx + n_neighbors + 1)
        return bool(np.all(counts[lo:hi] >= self.min_count_per_bin))

    def next_target_dsc(self, exclude_bg_bins: bool = True, class_idx: int | None = None) -> float:
        """
        Return the center of the bin at the heart of the LONGEST CONSECUTIVE
        EMPTY BIN SEQUENCE for the least-balanced class (or the given class).

        Strategy: rather than targeting the least-filled bin (which may be
        isolated and hard to fill), we identify the longest empty sequence
        and target its center.

        Parameters
        ----------
        class_idx : int or None
            If given, compute the target for that class.
            If None, automatically pick the least-balanced class.
        """
        if class_idx is None:
            class_idx = self.least_balanced_class()
        counts = self.counts_per_class[class_idx]

        filled_mask = counts >= self.min_count_per_bin  # True = filled

        if exclude_bg_bins:
            filled_mask[-1] = True  # Exclude the BG bin

        if np.all(filled_mask):
            return 0.5

        empty_mask = ~filled_mask
        boundaries = np.diff(empty_mask.astype(int))

        starts = np.where(boundaries == 1)[0] + 1
        ends   = np.where(boundaries == -1)[0]

        if empty_mask[0]:
            starts = np.concatenate([[0], starts])
        if empty_mask[-1]:
            ends = np.concatenate([ends, [len(empty_mask) - 1]])

        if len(starts) == 0 or len(ends) == 0:
            emptiest = np.where(empty_mask)[0][0] if np.any(empty_mask) else 0
            center = float((self.bin_edges[emptiest] + self.bin_edges[emptiest + 1]) / 2.0)
            return float(np.clip(center, 0.05, 0.95))

        lengths = ends - starts + 1
        longest_idx = np.argmax(lengths)
        longest_start = int(starts[longest_idx])
        longest_end   = int(ends[longest_idx])

        center_bin = (longest_start + longest_end) // 2
        center = float((self.bin_edges[center_bin] + self.bin_edges[center_bin + 1]) / 2.0)
        return float(np.clip(center, 0.05, 0.95))

    def next_target_class(self) -> int:
        """Return the class index that the next target_dsc is aimed at."""
        return self.least_balanced_class()

    def suggest_target_sequence(self, n: int = 4, class_idx: int | None = None) -> list[float]:
        if class_idx is None:
            class_idx = self.least_balanced_class()
        counts = self.counts_per_class[class_idx].copy().astype(float)
        counts[0] = np.inf
        counts[counts >= self.min_count_per_bin] = np.inf
        finite_indices = np.where(np.isfinite(counts))[0]
        if len(finite_indices) == 0:
            return [0.5]
        sorted_indices = finite_indices[np.argsort(counts[finite_indices])][:n]
        centers = [
            float((self.bin_edges[i] + self.bin_edges[i + 1]) / 2.0)
            for i in sorted_indices
        ]
        return [float(np.clip(c, 0.05, 0.95)) for c in centers]

    # -- Text summary ----------------------------------------------------------

    def summary(self) -> str:
        bal               = self.balanced_count()
        entropy           = self.histogram_entropy()
        min_b, avg_b, n_i = self.per_image_stats()
        pairs             = self.n_image_bin_pairs()
        max_pairs         = n_i * self.n_bins if n_i else 0

        # Per-class coverage summary
        coverages = self.coverage_per_class()
        if len(self.tracked_classes) == 1:
            cls = self.tracked_classes[0]
            n_filled = int((self.counts_per_class[cls] >= self.min_count_per_bin).sum())
            cov_str = f"FilledBins={n_filled}/{self.n_bins} ({100*coverages[cls]:.0f}%)"
        else:
            parts = [f"c{cls}={100*cov:.0f}%" for cls, cov in coverages.items()]
            cov_str = "Coverage[" + " | ".join(parts) + "]"

        return (
            f"Total={self.total:,}  "
            f"Balanced={bal:,}/{self.target_n_masks:,}  "
            f"Entropy={entropy:.3f}  "
            f"Pairs(img,bin)={pairs:,}/{max_pairs:,}  "
            f"MinBins/img={min_b}  "
            f"{cov_str}  "
            f"NextTarget={self.next_target_dsc():.2f}(c{self.least_balanced_class()})"
        )

    # -- JSON persistence ------------------------------------------------------

    def save(self, path: str) -> None:
        """Save the complete state (including history) to a JSON file."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        ibc_serial = {k: sorted(v) for k, v in self.image_bin_coverage.items()}
        # Serialize per-class counts
        counts_pc = {
            str(cls): arr.tolist()
            for cls, arr in self.counts_per_class.items()
        }
        state = {
            'n_bins':               self.n_bins,
            'min_count_per_bin':    self.min_count_per_bin,
            'min_bin_coverage':     self.min_bin_coverage,
            'target_n_masks':       self.target_n_masks,
            'primary_class':        self.primary_class,
            'tracked_classes':      self.tracked_classes,
            'counts_per_class':     counts_pc,
            # Backward compat: keep flat 'counts' for primary class
            'counts':               self.counts.tolist(),
            'total':                int(self.total),
            'image_bin_coverage':   ibc_serial,
            'history':              self.history,
        }
        with open(path, 'w') as f:
            json.dump(state, f, indent=2)

    @classmethod
    def load(cls, path: str, min_count=0) -> 'HistogramTracker':
        """Reload a tracker from a JSON file (with history)."""
        with open(path) as f:
            state = json.load(f)
        tracked = state.get('tracked_classes', [state['primary_class']])
        if min_count == 0:
            min_count = state['min_count_per_bin']
        print("loaded min count: ", min_count)
        tracker = cls(
            n_bins=state['n_bins'],
            min_count_per_bin=min_count,
            min_bin_coverage=state['min_bin_coverage'],
            target_n_masks=state['target_n_masks'],
            primary_class=state['primary_class'],
            tracked_classes=tracked,
        )
        # Load per-class counts
        if 'counts_per_class' in state:
            for cls_str, arr in state['counts_per_class'].items():
                cls_idx = int(cls_str)
                if cls_idx in tracker.counts_per_class:
                    tracker.counts_per_class[cls_idx] = np.array(arr, dtype=np.int64)
        else:
            # Legacy format: only flat 'counts' for primary class
            tracker.counts_per_class[tracker.primary_class] = np.array(
                state['counts'], dtype=np.int64
            )
        tracker.total   = state['total']
        tracker.history = state.get('history', [])
        tracker.image_bin_coverage = {
            k: set(v)
            for k, v in state.get('image_bin_coverage', {}).items()
        }
        return tracker

    # -- Visualizations --------------------------------------------------------

    def plot(self, save_path: str, title: str = '') -> None:
        """
        Simple histogram of the current DSC distribution.
        Red bars = unfilled bins, green = filled.
        One subplot per tracked class.
        """
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        centers = (self.bin_edges[:-1] + self.bin_edges[1:]) / 2.0
        n_cls = len(self.tracked_classes)

        fig, axes = plt.subplots(1, n_cls, figsize=(10 * n_cls, 4), squeeze=False)
        for i, cls in enumerate(self.tracked_classes):
            ax = axes[0, i]
            counts = self.counts_per_class[cls]
            colors = ['#d9534f' if c < self.min_count_per_bin else '#5cb85c'
                      for c in counts]
            ax.bar(centers, counts, width=1.0 / self.n_bins * 0.9,
                   color=colors, edgecolor='white', linewidth=0.5)
            ax.axhline(y=self.min_count_per_bin, color='orange',
                       linestyle='--', linewidth=1.5,
                       label=f'threshold = {self.min_count_per_bin:,}')
            ax.set_xlabel(f'DSC class {cls}')
            ax.set_ylabel('Number of masks')
            n_filled = int((counts >= self.min_count_per_bin).sum())
            ax.set_title(f'Class {cls}  |  {n_filled}/{self.n_bins} filled')
            ax.legend(fontsize=8)

        fig.suptitle(f'{title}  |  Total={self.total:,}', fontsize=13)
        fig.tight_layout()
        fig.savefig(save_path, dpi=100)
        plt.close(fig)

    def plot_history(self, save_path: str, title: str = '') -> None:
        """
        4-panel figure showing the historical evolution:

        +-----------------------------+--------------------------+
        |  1. Heatmap bins x batches  |  2. Current histogram    |
        |     (waterfall)             |     (red/green)          |
        +-----------------------------+--------------------------+
        |  3. Total masks vs batch    |  4. Filled bins vs batch |
        +-----------------------------+--------------------------+

        Phase markers (target / high / adaptive) are indicated
        at the top of the curves.
        """
        if not self.history:
            self.plot(save_path, title)
            return

        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        n_batches = len(self.history)
        centers   = (self.bin_edges[:-1] + self.bin_edges[1:]) / 2.0

        # Matrix bins x batches for the heatmap
        heatmap = np.array(
            [entry['counts_snapshot'] for entry in self.history],
            dtype=np.float64
        ).T  # shape (n_bins, n_batches)

        balanced  = [e.get('balanced_count', e.get('total', 0)) for e in self.history]
        entropies = [e.get('entropy', 0.0)                     for e in self.history]
        min_bins  = [e.get('min_bins_per_image', 0)            for e in self.history]
        n_filled  = [e['n_filled']                             for e in self.history]
        phases    = [e['phase']                                for e in self.history]
        targets   = [e['target_dsc']                           for e in self.history]

        # Colors by phase
        phase_colors = {'target': '#4e90d6', 'high': '#27ae60', 'adaptive': '#e67e22'}

        fig = plt.figure(figsize=(18, 10))
        fig.suptitle(f'{title}  --  {n_batches} batches  |  Total={self.total:,}',
                     fontsize=13, fontweight='bold', y=0.98)

        gs = gridspec.GridSpec(2, 2, figure=fig,
                               left=0.07, right=0.97,
                               top=0.92, bottom=0.09,
                               hspace=0.38, wspace=0.28)

        # -- Panel 1: Waterfall heatmap ----------------------------------------
        ax1 = fig.add_subplot(gs[0, 0])
        cmap = LinearSegmentedColormap.from_list(
            'qc', ['#1a1a2e', '#16213e', '#0f3460', '#533483',
                   '#e94560', '#f5a623', '#f8f8f8']
        )
        im = ax1.imshow(heatmap, aspect='auto', origin='lower',
                        extent=[0, n_batches, 0, 1],
                        cmap=cmap, interpolation='nearest')
        ax1.set_xlabel('Batch #')
        ax1.set_ylabel(f'DSC class {self.primary_class}')
        ax1.set_title('Waterfall: DSC distribution x batches')
        plt.colorbar(im, ax=ax1, label='Nb masks', pad=0.02)

        # Mark phase transitions
        prev_phase = None
        for i, (ph, tgt) in enumerate(zip(phases, targets)):
            if ph != prev_phase:
                ax1.axvline(x=i, color='white', linewidth=0.8, alpha=0.6)
                ax1.text(i + 0.2, 0.97, ph[:1].upper(),
                         color='white', fontsize=7, va='top',
                         transform=ax1.get_xaxis_transform())
                prev_phase = ph

        # -- Panel 2: Current histogram ----------------------------------------
        ax2 = fig.add_subplot(gs[0, 1])
        colors = ['#d9534f' if c < self.min_count_per_bin else '#5cb85c'
                  for c in self.counts]
        ax2.bar(centers, self.counts, width=1.0 / self.n_bins * 0.9,
                color=colors, edgecolor='white', linewidth=0.4)
        ax2.axhline(y=self.min_count_per_bin, color='orange',
                    linestyle='--', linewidth=1.5,
                    label=f'threshold = {self.min_count_per_bin:,}')
        ax2.set_xlabel(f'DSC class {self.primary_class}')
        ax2.set_ylabel('Nb masks')
        ax2.set_title('Current distribution  (green = filled)')
        ax2.legend(fontsize=8)

        # -- Panel 3: Per-image balancing & Entropy ----------------------------
        ax3 = fig.add_subplot(gs[1, 0])
        ax3.plot(range(n_batches), balanced, color='#3498db', linewidth=2,
                 label='Balanced DF')
        ax3.axhline(y=self.target_n_masks, color='red',
                    linestyle=':', linewidth=1.5,
                    label=f'target = {self.target_n_masks:,}')
        # Normalized entropy on secondary y-axis
        ax3b = ax3.twinx()
        ax3b.plot(range(n_batches), entropies, color='#e67e22',
                  linewidth=1.5, linestyle='--', alpha=0.8, label='Entropy')
        ax3b.plot(range(n_batches),
                  [b / self.n_bins for b in min_bins],
                  color='#9b59b6', linewidth=1.5, linestyle=':', alpha=0.8,
                  label='MinBins/img / N')
        ax3b.set_ylabel('Entropy / MinBins normalized', fontsize=8)
        ax3b.set_ylim(0, 1.05)
        ax3b.tick_params(axis='y', labelsize=7)
        ax3b.legend(fontsize=7, loc='lower right')
        ax3.set_xlabel('Batch #')
        ax3.set_ylabel('Balanced DF (masks)')
        ax3.set_title('Per-image balancing & Entropy')
        ax3.legend(fontsize=8, loc='upper left')
        ax3.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{int(x):,}'))

        # Color the background by phase
        prev_i, prev_ph = 0, phases[0] if phases else 'target'
        for i, ph in enumerate(phases[1:], start=1):
            if ph != prev_ph or i == n_batches - 1:
                end = i if ph != prev_ph else n_batches
                ax3.axvspan(prev_i, end, alpha=0.08,
                            color=phase_colors.get(prev_ph, 'gray'))
                prev_i, prev_ph = i, ph

        # -- Panel 4: Filled bins vs batch -------------------------------------
        ax4 = fig.add_subplot(gs[1, 1])
        coverage_pct = [100 * f / self.n_bins for f in n_filled]
        ax4.plot(range(n_batches), coverage_pct, color='#27ae60', linewidth=2)
        ax4.axhline(y=100 * self.min_bin_coverage, color='orange',
                    linestyle='--', linewidth=1.5,
                    label=f'target = {100*self.min_bin_coverage:.0f}%')
        ax4.set_xlabel('Batch #')
        ax4.set_ylabel('% bins filled')
        ax4.set_ylim(0, 105)
        ax4.set_title('Evolution: histogram coverage')
        ax4.legend(fontsize=8)

        # Annotate the target DSC used at each change
        prev_tgt, prev_ph = None, None
        for i, (tgt, ph) in enumerate(zip(targets, phases)):
            if tgt != prev_tgt or ph != prev_ph:
                ax4.annotate(
                    f't={tgt:.2f}',
                    xy=(i, coverage_pct[i]),
                    xytext=(i, min(coverage_pct[i] + 6, 102)),
                    fontsize=6, color=phase_colors.get(ph, 'gray'),
                    ha='center',
                    arrowprops=dict(arrowstyle='-', color='lightgray', lw=0.5),
                )
                prev_tgt, prev_ph = tgt, ph

        fig.savefig(save_path, dpi=120, bbox_inches='tight')
        plt.close(fig)

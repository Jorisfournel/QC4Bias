"""
Suivi en temps réel de l'histogramme DSC pour une architecture donnée.

Rôles :
  1. Mémoriser la distribution empirique des DSC générés.
  2. Décider quand l'histogramme est "suffisamment riche et équilibré".
  3. Proposer le prochain target_dsc à utiliser pour combler les bins vides.
  4. Sauvegarder/charger l'état pour reprendre une génération interrompue.
  5. Produire des figures historiques (waterfall, courbes d'évolution).
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')   # sans display
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import LinearSegmentedColormap
from typing import Sequence


class HistogramTracker:
    """
    Suit l'histogramme du DSC primaire (ex. dc_class1 = Myo)
    d'une architecture donnée.

    Chaque appel à record_salve() enregistre un snapshot de l'état courant
    dans self.history, ce qui permet de tracer l'évolution dans le temps.

    Parameters
    ----------
    n_bins : int
        Nombre de bins pour [0, 1].
    min_count_per_bin : int
        Nombre minimum d'échantillons par bin pour considérer ce bin "rempli".
    min_bin_coverage : float
        Fraction minimale de bins remplis (0.0 à 1.0) pour déclencher l'arrêt.
    target_n_masks : int
        Nombre total cible de masques.
    primary_class : int
        Indice de la classe principale trackée (ex. 1 pour Myo).
    """

    def __init__(
        self,
        n_bins: int = 20,
        min_count_per_bin: int = 2_000,
        min_bin_coverage: float = 0.80,
        target_n_masks: int = 100_000,
        primary_class: int = 1,
    ):
        self.n_bins             = n_bins
        self.min_count_per_bin  = min_count_per_bin
        self.min_bin_coverage   = min_bin_coverage
        self.target_n_masks     = target_n_masks
        self.primary_class      = primary_class

        # Histogramme cumulatif courant
        self.counts          = np.zeros(n_bins, dtype=np.int64)
        self.total           = 0   # tous les masques (toutes phases)
        self.total_balanced  = 0   # masques des phases d'équilibrage (target/sequence)
        self.bin_edges       = np.linspace(0.0, 1.0, n_bins + 1)

        # Historique : une entrée par salve enregistrée via record_salve()
        # Chaque entrée : {'epoch', 'phase', 'target_dsc', 'counts_snapshot',
        #                  'total', 'n_filled'}
        self.history: list[dict] = []

    # ── Mise à jour ──────────────────────────────────────────────────────────

    def update(self, dsc_values: Sequence[float], count_for_balance: bool = True) -> None:
        """
        Ajoute des valeurs DSC à l'histogramme cumulatif.

        Parameters
        ----------
        dsc_values : séquence de floats
        count_for_balance : si True, incrémente aussi total_balanced
            (False pour la phase haute qualité initiale, dont les masques
            ne doivent pas compter dans le critère d'arrêt N_TARGET_MASKS).
        """
        arr     = np.asarray(dsc_values, dtype=np.float32)
        indices = np.clip(
            np.digitize(arr, self.bin_edges[1:-1]),
            0, self.n_bins - 1
        )
        for idx in indices:
            self.counts[idx] += 1
        self.total += len(arr)
        if count_for_balance:
            self.total_balanced += len(arr)

    def record_salve(
        self,
        epoch: int,
        phase: str,
        target_dsc: float,
        n_new: int,
    ) -> None:
        """
        Enregistre un snapshot de l'état courant dans l'historique.
        À appeler après chaque salve (après update()).

        Parameters
        ----------
        epoch      : numéro d'époque global
        phase      : 'target' | 'high' | 'sequence'
        target_dsc : valeur cible utilisée durant cette phase
        n_new      : nombre de masques ajoutés lors de cette salve
        """
        n_filled = int((self.counts >= self.min_count_per_bin).sum())
        self.history.append({
            'epoch':            epoch,
            'phase':            phase,
            'target_dsc':       round(float(target_dsc), 3),
            'n_new':            n_new,
            'counts_snapshot':  self.counts.copy().tolist(),
            'total':            int(self.total),
            'total_balanced':   int(self.total_balanced),
            'n_filled':         n_filled,
            'coverage':         round(n_filled / self.n_bins, 3),
        })

    # ── Critère d'arrêt ──────────────────────────────────────────────────────

    def is_balanced(self) -> bool:
        # Seuls les masques des phases d'équilibrage (target/sequence) comptent
        if self.total_balanced < self.target_n_masks:
            return False
        n_filled = int((self.counts >= self.min_count_per_bin).sum())
        return (n_filled / self.n_bins) >= self.min_bin_coverage

    # ── Choix adaptatif du prochain target_dsc ───────────────────────────────

    def target_bins_filled(self, target_dsc: float, n_neighbors: int = 1) -> bool:
        """
        Retourne True si le bin correspondant à target_dsc et ses n_neighbors
        voisins immédiats sont tous remplis (counts >= min_count_per_bin).
        """
        center_idx = int(np.clip(
            np.digitize([target_dsc], self.bin_edges[1:-1])[0],
            0, self.n_bins - 1
        ))
        lo = max(0, center_idx - n_neighbors)
        hi = min(self.n_bins, center_idx + n_neighbors + 1)
        return bool(np.all(self.counts[lo:hi] >= self.min_count_per_bin))

    def next_target_dsc(self, exclude_bg_bins: bool = True) -> float:
        counts = self.counts.copy()
        if exclude_bg_bins:
            counts[0] = counts.max() + 1
        emptiest = int(np.argmin(counts))
        center   = float((self.bin_edges[emptiest] + self.bin_edges[emptiest + 1]) / 2.0)
        return float(np.clip(center, 0.05, 0.95))

    def suggest_target_sequence(self, n: int = 4) -> list[float]:
        counts = self.counts.copy()
        counts[0] = counts.max() + 1
        emptiest_indices = np.argsort(counts)[:n]
        centers = [
            float((self.bin_edges[i] + self.bin_edges[i + 1]) / 2.0)
            for i in emptiest_indices
        ]
        return [float(np.clip(c, 0.05, 0.95)) for c in centers]

    # ── Résumé texte ─────────────────────────────────────────────────────────

    def summary(self) -> str:
        n_filled = int((self.counts >= self.min_count_per_bin).sum())
        coverage = n_filled / self.n_bins
        return (
            f"Total={self.total:,}  "
            f"Équilibrage={self.total_balanced:,}/{self.target_n_masks:,}  "
            f"Bins remplis={n_filled}/{self.n_bins} ({100*coverage:.0f}%)  "
            f"Prochain target={self.next_target_dsc():.2f}"
        )

    # ── Persistance JSON ─────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        """Sauvegarde l'état complet (dont l'historique) dans un fichier JSON."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        state = {
            'n_bins':            self.n_bins,
            'min_count_per_bin': self.min_count_per_bin,
            'min_bin_coverage':  self.min_bin_coverage,
            'target_n_masks':    self.target_n_masks,
            'primary_class':     self.primary_class,
            'counts':            self.counts.tolist(),
            'total':             int(self.total),
            'total_balanced':    int(self.total_balanced),
            'history':           self.history,
        }
        with open(path, 'w') as f:
            json.dump(state, f, indent=2)

    @classmethod
    def load(cls, path: str) -> 'HistogramTracker':
        """Recharge un tracker depuis un fichier JSON (avec historique)."""
        with open(path) as f:
            state = json.load(f)
        tracker = cls(
            n_bins=state['n_bins'],
            min_count_per_bin=state['min_count_per_bin'],
            min_bin_coverage=state['min_bin_coverage'],
            target_n_masks=state['target_n_masks'],
            primary_class=state['primary_class'],
        )
        tracker.counts          = np.array(state['counts'], dtype=np.int64)
        tracker.total           = state['total']
        tracker.total_balanced  = state.get('total_balanced', 0)
        tracker.history         = state.get('history', [])
        return tracker

    # ── Visualisations ────────────────────────────────────────────────────────

    def plot(self, save_path: str, title: str = '') -> None:
        """
        Histogramme simple de la distribution DSC courante.
        Barres rouges = bins non remplis, vertes = remplis.
        """
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        centers = (self.bin_edges[:-1] + self.bin_edges[1:]) / 2.0
        colors  = ['#d9534f' if c < self.min_count_per_bin else '#5cb85c'
                   for c in self.counts]

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.bar(centers, self.counts, width=1.0 / self.n_bins * 0.9,
               color=colors, edgecolor='white', linewidth=0.5)
        ax.axhline(y=self.min_count_per_bin, color='orange',
                   linestyle='--', linewidth=1.5,
                   label=f'seuil = {self.min_count_per_bin:,}')
        ax.set_xlabel(f'DSC class {self.primary_class}')
        ax.set_ylabel('Nombre de masques')
        ax.set_title(f'{title}  |  Total={self.total:,}')
        ax.legend()
        fig.tight_layout()
        fig.savefig(save_path, dpi=100)
        plt.close(fig)

    def plot_history(self, save_path: str, title: str = '') -> None:
        """
        Figure 4 panneaux montrant l'évolution historique :

        ┌─────────────────────────────┬──────────────────────────┐
        │  1. Heatmap bins × salves   │  2. Histogramme courant  │
        │     (waterfall)             │     (rouge/vert)          │
        ├─────────────────────────────┼──────────────────────────┤
        │  3. Total masques vs salve  │  4. Bins remplis vs salve │
        └─────────────────────────────┴──────────────────────────┘

        Les marqueurs de phase (target / high / adaptive) sont indiqués
        en haut des courbes.
        """
        if not self.history:
            self.plot(save_path, title)
            return

        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        n_salves = len(self.history)
        centers  = (self.bin_edges[:-1] + self.bin_edges[1:]) / 2.0

        # Matrice bins × salves pour la heatmap
        heatmap = np.array(
            [entry['counts_snapshot'] for entry in self.history],
            dtype=np.float64
        ).T  # shape (n_bins, n_salves)

        totals    = [e['total']      for e in self.history]
        n_filled  = [e['n_filled']   for e in self.history]
        phases    = [e['phase']      for e in self.history]
        targets   = [e['target_dsc'] for e in self.history]

        # Couleurs par phase
        phase_colors = {'target': '#4e90d6', 'high': '#27ae60', 'adaptive': '#e67e22'}

        fig = plt.figure(figsize=(18, 10))
        fig.suptitle(f'{title}  —  {n_salves} salves  |  Total={self.total:,}',
                     fontsize=13, fontweight='bold', y=0.98)

        gs = gridspec.GridSpec(2, 2, figure=fig,
                               left=0.07, right=0.97,
                               top=0.92, bottom=0.09,
                               hspace=0.38, wspace=0.28)

        # ── Panneau 1 : Heatmap waterfall ─────────────────────────────────
        ax1 = fig.add_subplot(gs[0, 0])
        cmap = LinearSegmentedColormap.from_list(
            'qc', ['#1a1a2e', '#16213e', '#0f3460', '#533483',
                   '#e94560', '#f5a623', '#f8f8f8']
        )
        im = ax1.imshow(heatmap, aspect='auto', origin='lower',
                        extent=[0, n_salves, 0, 1],
                        cmap=cmap, interpolation='nearest')
        ax1.set_xlabel('Salve n°')
        ax1.set_ylabel(f'DSC class {self.primary_class}')
        ax1.set_title('Waterfall : distribution DSC × salves')
        plt.colorbar(im, ax=ax1, label='Nb masques', pad=0.02)

        # Ligne horizontale = seuil (en valeur DSC, pas en count → skip)
        # Marquer les changements de phase
        prev_phase = None
        for i, (ph, tgt) in enumerate(zip(phases, targets)):
            if ph != prev_phase:
                ax1.axvline(x=i, color='white', linewidth=0.8, alpha=0.6)
                ax1.text(i + 0.2, 0.97, ph[:1].upper(),
                         color='white', fontsize=7, va='top',
                         transform=ax1.get_xaxis_transform())
                prev_phase = ph

        # ── Panneau 2 : Histogramme courant ──────────────────────────────
        ax2 = fig.add_subplot(gs[0, 1])
        colors = ['#d9534f' if c < self.min_count_per_bin else '#5cb85c'
                  for c in self.counts]
        ax2.bar(centers, self.counts, width=1.0 / self.n_bins * 0.9,
                color=colors, edgecolor='white', linewidth=0.4)
        ax2.axhline(y=self.min_count_per_bin, color='orange',
                    linestyle='--', linewidth=1.5,
                    label=f'seuil = {self.min_count_per_bin:,}')
        ax2.set_xlabel(f'DSC class {self.primary_class}')
        ax2.set_ylabel('Nb masques')
        ax2.set_title('Distribution courante  (vert = rempli)')
        ax2.legend(fontsize=8)

        # ── Panneau 3 : Total masques vs salve ────────────────────────────
        ax3 = fig.add_subplot(gs[1, 0])
        ax3.plot(range(n_salves), totals, color='#3498db', linewidth=2)
        ax3.axhline(y=self.target_n_masks, color='red',
                    linestyle=':', linewidth=1.5,
                    label=f'cible = {self.target_n_masks:,}')
        ax3.set_xlabel('Salve n°')
        ax3.set_ylabel('Total masques')
        ax3.set_title('Évolution : total masques générés')
        ax3.legend(fontsize=8)
        ax3.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{int(x):,}'))

        # Colorier le fond par phase
        prev_i, prev_ph = 0, phases[0] if phases else 'target'
        for i, ph in enumerate(phases[1:], start=1):
            if ph != prev_ph or i == n_salves - 1:
                end = i if ph != prev_ph else n_salves
                ax3.axvspan(prev_i, end, alpha=0.08,
                            color=phase_colors.get(prev_ph, 'gray'))
                prev_i, prev_ph = i, ph

        # ── Panneau 4 : Bins remplis vs salve ────────────────────────────
        ax4 = fig.add_subplot(gs[1, 1])
        coverage_pct = [100 * f / self.n_bins for f in n_filled]
        ax4.plot(range(n_salves), coverage_pct, color='#27ae60', linewidth=2)
        ax4.axhline(y=100 * self.min_bin_coverage, color='orange',
                    linestyle='--', linewidth=1.5,
                    label=f'objectif = {100*self.min_bin_coverage:.0f}%')
        ax4.set_xlabel('Salve n°')
        ax4.set_ylabel('% bins remplis')
        ax4.set_ylim(0, 105)
        ax4.set_title('Évolution : couverture de l\'histogramme')
        ax4.legend(fontsize=8)

        # Annoter le target DSC utilisé à chaque changement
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

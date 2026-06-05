import os
import math
import shutil

import pandas as pd
import numpy as np
from PIL import Image

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import gaussian_kde



def plot_pie_charts_or_density_from_df(df, columns, title_dict, show_percentages=True, slice_font_size=14, title_font_size=16, chart_size=300, overall_title=None, overall_title_size=20):
    """
    Plots aligned pie charts or density curves based on the variable type using Plotly. 
    Pie charts are used for categorical variables, and density curves for continuous variables.

    Parameters:
    - df: Pandas DataFrame containing the data.
    - columns: List of column names in the DataFrame to plot. 
               Categorical columns will have pie charts, continuous columns will have density curves.
    - title_dict: Dictionary with titles for each plot. Keys should match column names from the DataFrame.
    - show_percentages: Boolean, if True shows percentages in slices (for pie charts), else shows group names.
    - slice_font_size: Integer, font size for the text inside pie slices.
    - title_font_size: Integer, font size for the titles above plots.
    - chart_size: Integer, size of each plot (affects width and height).
    - overall_title: String, the main title to display above all plots.
    - overall_title_size: Integer, font size for the overall title.

    Returns:
    - fig: Plotly figure with aligned pie charts or density curves.
    """

    num_charts = len(columns)
    
    # Determine subplot types: 'domain' for pie charts, 'xy' for density curves
    specs = []
    for col in columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            specs.append({'type': 'xy'})  # Continuous: use 'xy' for density curves
        else:
            specs.append({'type': 'domain'})  # Categorical: use 'domain' for pie charts

    # Create a subplot with 1 row and multiple columns
    fig = make_subplots(rows=1, cols=num_charts, subplot_titles=[title_dict[col] for col in columns],
                        specs=[specs])  # Specify subplot types

    # Define a list of color palettes (you can modify this with your own color lists)
    color_palettes = [
        ['#636EFA', '#EF553B', '#00CC96', '#AB63FA'],  # Palette 1
        ['#FFA07A', '#20B2AA', '#FF69B4', '#9370DB'],  # Palette 2
        ['#FFD700', '#ADFF2F', '#FF4500', '#4682B4'],  # Palette 3
        ['#8A2BE2', '#FF6347', '#3CB371', '#FFD700']   # Palette 4
    ]

    # Loop through each column and generate the appropriate plot
    for i, col in enumerate(columns, 1):
        # Check if the column is continuous or categorical
        if pd.api.types.is_numeric_dtype(df[col].dropna()):
            # Continuous variable: Plot a density curve using Plotly
            data = df[col].dropna()  # Remove NaN values
            density = gaussian_kde(data)  # Estimate the density
            x_values = np.linspace(data.min(), data.max(), 100)  # Generate a range of values for x-axis
            y_values = density(x_values)  # Calculate the density values for those x-values

            # Add the density curve to the subplot
            fig.add_trace(
                go.Scatter(x=x_values, y=y_values, mode='lines', fill='tozeroy', showlegend=False),# line=dict(color='#636EFA')),
                row=1, col=i
            )

            # Update the layout of the figure to remove gridlines and background elements for continuous plots
            fig.update_xaxes(showgrid=False, zeroline=True, showline=True, linewidth=2, linecolor='black', row=1, col=i)  # Display only x-axis
            fig.update_yaxes(showgrid=False, zeroline=False, showline=False, showticklabels=False, row=1, col=i)  # Remove y-axis, grid, and tick labels
            fig.update_layout(
                    xaxis = dict(
                    tickfont = dict(size=20)))

            fig.update_layout(
                 plot_bgcolor='white'  # Set the background color to white
                   )
            
        else:
            # Categorical variable: Plot a pie chart
            value_counts = df[col].value_counts()
            unique_categories = len(df[col].unique())
            if unique_categories > 6:
                delta = 3
            else:
                delta = 0

            labels = value_counts.index.tolist()
            values = value_counts.values.tolist()

            # Choose whether to show percentages or group names in the chart
            if show_percentages:
                hoverinfo = "label+percent"
                textinfo = "percent"
            else:
                hoverinfo = "label+value"
                textinfo = "label"

            # Select a color palette for the current pie chart
            colors = color_palettes[i % len(color_palettes)]  # Cycle through the color palettes

            # Add the pie chart to the subplot
            #fig.add_trace(
            #    go.Pie(labels=labels, values=values, hoverinfo=hoverinfo, textinfo=textinfo, textfont_size=slice_font_size,
            #           ),  # Set colors here
            #    row=1, col=i
            #)
            fig.add_trace(go.Pie(labels=labels, values=values, textfont_size=slice_font_size, showlegend=True), row=1, col=i)
            fig.update_traces(hoverinfo='none', textinfo='none', textfont_size=slice_font_size,insidetextorientation='horizontal',
                #  marker=dict(colors=color_palettes[0], line=dict(color='#000000', width=2)))
                 marker=dict(line=dict(color='#000000', width=2)))
            fig.update_layout(legend=dict(font=dict(size= slice_font_size - delta)
))
            
    # Update layout for subplot titles and overall layout
    fig.update_layout(
        height=chart_size,  # Control the size of the plots
        width=chart_size * num_charts,  # Adjust width based on the number of charts
        showlegend=True,  # Remove legend if not needed
        title={
            'text': overall_title,  # Set the overall title
            'x': 0.5,  # Center the title
            'xanchor': 'center',  # Set title alignment
            'font': {'size': overall_title_size}  # Set font size for the overall title
        }
    )
    
    
    # Set custom font size for the subplot titles
    fig.update_annotations(font_size=title_font_size)
    
    return fig


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

def plot_pie_charts_or_density_from_df(
    df, 
    columns, 
    title_dict, 
    show_percentages=True, 
    slice_font_size=14, 
    title_font_size=16, 
    chart_size=4, 
    overall_title=None, 
    overall_title_size=20
):
    """
    Plots aligned pie charts or density curves based on the variable type using Matplotlib.
    Pie charts are used for categorical variables, and density curves for continuous variables.

    Parameters:
    - df: Pandas DataFrame containing the data.
    - columns: List of column names to plot.
    - title_dict: Dict mapping each column name to its title.
    - show_percentages: If True, show percentages in pie slices; else show labels.
    - slice_font_size: Font size for text inside pie slices.
    - title_font_size: Font size for individual plot titles.
    - chart_size: Size of each subplot (in inches).
    - overall_title: Optional string title above all plots.
    - overall_title_size: Font size of the overall title.
    """

    num_charts = len(columns)
    fig, axes = plt.subplots(1, num_charts, figsize=(chart_size * num_charts, chart_size))

    # Ensure axes is iterable even for one plot
    if num_charts == 1:
        axes = [axes]

    color_palettes = [
        ['#636EFA', '#EF553B', '#00CC96', '#AB63FA'],
        ['#FFA07A', '#20B2AA', '#FF69B4', '#9370DB'],
        ['#FFD700', '#ADFF2F', '#FF4500', '#4682B4'],
        ['#8A2BE2', '#FF6347', '#3CB371', '#FFD700']
    ]

    for i, col in enumerate(columns):
        ax = axes[i]
        data = df[col].dropna()

        if pd.api.types.is_numeric_dtype(data):
            # Continuous variable → density plot
            density = gaussian_kde(data)
            x_vals = np.linspace(data.min(), data.max(), 200)
            y_vals = density(x_vals)

            ax.plot(x_vals, y_vals, color="#636EFA", lw=2)
            ax.fill_between(x_vals, y_vals, color="#636EFA", alpha=0.3)
            ax.set_title(title_dict.get(col, col), fontsize=title_font_size)
            ax.tick_params(axis='x', labelsize=12)
            ax.set_yticks([])
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_visible(False)

        else:
            # Categorical variable → pie chart
            counts = data.value_counts()
            labels = counts.index.tolist()
            values = counts.values.tolist()

            colors = color_palettes[i % len(color_palettes)]

            if show_percentages:
                autopct = '%1.1f%%'
                labeldistance = 1.1
            else:
                autopct = None
                labeldistance = 1.2

            wedges, texts, autotexts = ax.pie(
                values,
                labels=labels if not show_percentages else None,
                autopct=autopct,
                colors=colors,
                startangle=90,
                textprops={'fontsize': slice_font_size},
                wedgeprops={'edgecolor': 'black', 'linewidth': 1.5}
            )

            if show_percentages:
                for t in autotexts:
                    t.set_fontsize(slice_font_size)

            ax.set_title(title_dict.get(col, col), fontsize=title_font_size)

        ax.axis('equal')  # Make pies circular

    if overall_title:
        fig.suptitle(overall_title, fontsize=overall_title_size)

    plt.tight_layout(rect=[0, 0, 1, 0.95] if overall_title else None)
    return fig


def plot_and_save_pie_charts_or_density(df, dataset_visualization_parameters, temp_dir, output_path, show_percentages=True, slice_font_size=14, title_font_size=16, chart_size=300, overall_title=None, overall_title_size=20):
    """
    Plots and saves pie charts or density curves based on the variable type using Plotly.
    Saves each plot individually as an image, and later concatenates them into a grid.

    Parameters:
    - df: Pandas DataFrame containing the data.
    - columns: List of column names in the DataFrame to plot. 
    - title_dict: Dictionary with titles for each plot. Keys should match column names from the DataFrame.
    - output_dir: Directory to save the individual plot images.
    - show_percentages: Boolean, if True shows percentages in slices (for pie charts), else shows group names.
    - slice_font_size: Integer, font size for the text inside pie slices.
    - title_font_size: Integer, font size for the titles above plots.
    - chart_size: Integer, size of each plot (affects width and height).
    - overall_title: String, the main title to display above all plots.
    - overall_title_size: Integer, font size for the overall title.
    """
    if not os.path.exists(temp_dir):
        os.makedirs(temp_dir)
    
    image_paths = []
    columns = dataset_visualization_parameters['columns_to_plot']
    title_dict = dataset_visualization_parameters['titles']

    # Loop through each column and generate the plot, then save the image
    for col in columns:
        # Generate a single plot for the current column
        fig = plot_pie_charts_or_density_from_df(df, columns=[col], title_dict=title_dict, 
                                                 show_percentages=show_percentages, slice_font_size=slice_font_size, 
                                                 title_font_size=title_font_size, chart_size=chart_size, 
                                                 overall_title=overall_title, overall_title_size=overall_title_size)
        
        # Save the figure as an image
        
        img_path = os.path.join(temp_dir, f"{col}.png")
        plt.savefig(img_path, dpi=100)
        #fig.write_image(img_path, scale=5)
        image_paths.append(img_path)
    
    concat_images(temp_dir, image_paths, output_path=output_path, images_per_row=4, chart_size=5*chart_size)
    

def concat_images(output_dir, image_paths, output_path, images_per_row=4, chart_size=400):

    """
    Concatenate images in a grid with a maximum number of images per row.

    Parameters:
    - image_paths: List of paths to images to concatenate.
    - output_path: Path to save the final concatenated image.
    - images_per_row: Maximum number of images per row in the grid.
    - chart_size: Size of each image (assuming all images are square and of the same size).
    """
    num_images = len(image_paths)
    num_rows = math.ceil(num_images / images_per_row)

    # Create a blank canvas for the final image
    total_width = images_per_row * chart_size
    total_height = num_rows * chart_size
    final_image = Image.new('RGB', (total_width, total_height), (255, 255, 255))

    # Paste each image into the canvas
    for idx, img_path in enumerate(image_paths):
        img = Image.open(img_path)
        row = idx // images_per_row
        col = idx % images_per_row
        final_image.paste(img, (col * chart_size, row * chart_size))
    
    # Save the final concatenated image
    final_image.save(output_path)
    #shutil.rmtree(output_dir)

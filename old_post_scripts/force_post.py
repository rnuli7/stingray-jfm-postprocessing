import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import os
import matplotlib.font_manager as fm

# Define the folder names and files to read
folders = ["uniform_post", "freq_post", "phase_post", "amp_post"]
modulation = ["In-line Swimming", "Frequency Modification", "Phase Modification", "Amplitude Modification"]
files_to_read = ["FORCE1.TXT", "RIGHT_PEC_F.TXT", "LEFT_PEC_F.TXT"]
t_min = 0.42
t_max = 0.84

# Custom RGB values for text and bounding box color
def rgb_to_mpl(rgb):
    return tuple([x / 255.0 for x in rgb])

axis_label_color = rgb_to_mpl((249, 247, 246))  # White
title_color = rgb_to_mpl((249, 247, 246))       # White
spine_color = rgb_to_mpl((249, 247, 246))       # White

# Specify the custom font path
font_path = "/Users/rnuli95/Library/Fonts/LibreBaskerville-Regular.ttf"
custom_font = fm.FontProperties(fname=font_path)

def read_and_average_data(filename):
    data_by_N = defaultdict(lambda: {"T": [], "TOTAL_X": [], "TOTAL_Y": [], "TOTAL_Z": []})

    try:
        with open(filename, 'r') as file:
            line_buffer = ""
            for line in file:
                if line_buffer:
                    line = line_buffer + " " + line.strip()
                    line_buffer = ""
                else:
                    line = line.strip()

                values = line.split()
                if len(values) < 11:
                    line_buffer = line
                    continue

                try:
                    n = int(values[0])
                    data_by_N[n]["T"].append(float(values[1]))
                    data_by_N[n]["TOTAL_X"].append(-float(values[4]))  # Negate the force
                    data_by_N[n]["TOTAL_Y"].append(float(values[7]))  # Negate the force
                    data_by_N[n]["TOTAL_Z"].append(float(values[10]))  # Negate the force
                except ValueError:
                    print("Skipping line due to ValueError:", line)

        T_avg = np.mean([np.mean(data["T"]) for data in data_by_N.values()])
        TOTAL_X_avg = np.mean([np.mean(data["TOTAL_X"]) for data in data_by_N.values()])
        TOTAL_Y_avg = np.mean([np.mean(data["TOTAL_Y"]) for data in data_by_N.values()])
        TOTAL_Z_avg = np.mean([np.mean(data["TOTAL_Z"]) for data in data_by_N.values()])

        return T_avg, TOTAL_X_avg, TOTAL_Y_avg, TOTAL_Z_avg

    except FileNotFoundError:
        print(f"File not found: {filename}")
        return 0, 0, 0, 0

# Prepare results
results = {}
for folder in folders:
    folder_results = {}
    for file_name in files_to_read:
        file_path = os.path.join(folder, file_name)
        T, TOTAL_X, TOTAL_Y, TOTAL_Z = read_and_average_data(file_path)
        folder_results[file_name] = {"TOTAL_X_avg": TOTAL_X, "TOTAL_Y_avg": TOTAL_Y, "TOTAL_Z_avg": TOTAL_Z}
    results[folder] = folder_results

# Extract data for plotting
def extract_data(force_key):
    total_avg = []
    right_avg = []
    left_avg = []
    for folder in folders:
        total = results[folder]["FORCE1.TXT"][force_key]
        right = results[folder]["RIGHT_PEC_F.TXT"][force_key]
        left = results[folder]["LEFT_PEC_F.TXT"][force_key]

        total_avg.append(total)
        right_avg.append(right)
        left_avg.append(left)
    return total_avg, right_avg, left_avg

# Function to convert RGB to Matplotlib format
def rgb_to_mpl(rgb):
    return tuple([x / 255.0 for x in rgb])

# Define a function for plotting
def plot_force_data(total_avg, right_avg, left_avg, ylabel, output_filename):
    bar_height = 0.15
    y = np.linspace(0, len(folders) - 1, len(folders)) * 0.5

    fig, ax = plt.subplots(figsize=(8, 6), facecolor='none')

    # Plot the total bars with no face color (transparent)
    ax.barh(y, total_avg, height=bar_height, color='none', edgecolor='lightgrey', linewidth=1.5, label='Thrust Force - $F_T$')

    # Add shaded contributions for LEFT and RIGHT
    right_color = rgb_to_mpl((13, 53, 94))  # Right Contribution RGB Color
    for i in range(len(folders)):
        ax.barh(
            y[i], left_avg[i], height=bar_height,
            color='dodgerblue', alpha=0.8, label='Left Contribution' if i == 0 else ""
        )
        ax.barh(
            y[i], right_avg[i], height=bar_height, left=left_avg[i],
            color=right_color, alpha=0.8, label='Right Contribution' if i == 0 else ""
        )

    # Draw a prominent dashed line indicating 50% of the total force
    for i, total in enumerate(total_avg):
        ax.plot(
            [0.5 * total, 0.5 * total],
            [y[i] - bar_height / 2, y[i] + bar_height / 2],
            linestyle='--', color='white', linewidth=1.5
        )

    # Customizing the plot appearance
    ax.set_yticks(y)
    ax.set_yticklabels(modulation, color=axis_label_color, fontproperties=custom_font, fontsize=22)
    ax.set_xlabel(ylabel, color=axis_label_color, fontproperties=custom_font, fontsize=22)
    
    # Update x-axis tick colors
   # Update x-axis tick colors and increase the font size
    ax.tick_params(axis='x', colors=axis_label_color, labelsize=18)


    # Customize the spines
    for spine in ax.spines.values():
        spine.set_edgecolor(spine_color)

    # Set the grid and make the plot transparent
    ax.grid(axis='x', color=spine_color, alpha=0.3)
    fig.patch.set_alpha(0)

    # Add legend
    ax.legend(
        loc='upper right', frameon=False, fontsize=24, prop=custom_font,
        labelcolor=axis_label_color
    )

    # Save the plot as an SVG file with a transparent background
    plt.savefig(output_filename, format='svg', transparent=True)

    # Show the plot
    plt.show()

# Plot TOTAL_X
total_x_avg, right_x_avg, left_x_avg = extract_data("TOTAL_X_avg")
plot_force_data(total_x_avg, right_x_avg, left_x_avg, "Thrust Force - $F_T$", "force_x.svg")

# Plot TOTAL_Y
total_y_avg, right_y_avg, left_y_avg = extract_data("TOTAL_Y_avg")
plot_force_data(total_y_avg, right_y_avg, left_y_avg, "Vertical Force - $F_Y$", "force_y.svg")

# Plot TOTAL_Z
total_z_avg, right_z_avg, left_z_avg = extract_data("TOTAL_Z_avg")
plot_force_data(total_z_avg, right_z_avg, left_z_avg, "Spanwise Force - $F_Z$", "force_z.svg")


def read_data_for_time_interval(filename, t_min, t_max):
    """Read data from file and filter by time interval."""
    data_by_N = defaultdict(lambda: {"T": [], "TOTAL_X": [], "TOTAL_Y": [], "TOTAL_Z": []})
    filtered_data = {"T": [], "RIGHT": [], "LEFT": []}

    try:
        with open(filename, 'r') as file:
            line_buffer = ""
            for line in file:
                if line_buffer:
                    line = line_buffer + " " + line.strip()
                    line_buffer = ""
                else:
                    line = line.strip()

                values = line.split()
                if len(values) < 11:
                    line_buffer = line
                    continue

                try:
                    t = float(values[1])
                    right_ft = -float(values[7])  # RIGHT_PEC_F
                    left_ft = float(values[10])  # LEFT_PEC_F
                    
                    if t_min <= t <= t_max:
                        filtered_data["T"].append(t)
                        filtered_data["RIGHT"].append(right_ft)
                        filtered_data["LEFT"].append(left_ft)

                except ValueError:
                    print("Skipping line due to ValueError:", line)

        return filtered_data

    except FileNotFoundError:
        print(f"File not found: {filename}")
        return {"T": [], "RIGHT": [], "LEFT": []}

# Define a function for plotting filtered data
def plot_time_filtered_data(filtered_data, ylabel, output_filename):
    """Plot filtered data for right and left thrust forces over time."""
    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot right and left thrust forces
    ax.plot(
        filtered_data["T"], filtered_data["RIGHT"],
        label='Right Contribution', color='dodgerblue', linewidth=2
    )
    ax.plot(
        filtered_data["T"], filtered_data["LEFT"],
        label='Left Contribution', color='crimson', linewidth=2
    )

    # Customizing the plot appearance
    ax.set_xlabel("Time (s)", color=axis_label_color, fontproperties=custom_font, fontsize=18)
    ax.set_ylabel(ylabel, color=axis_label_color, fontproperties=custom_font, fontsize=18)
    ax.set_title("Thrust Forces for Amplitude Modification", color=title_color, fontproperties=custom_font, fontsize=20)

    # Customize x-axis and y-axis tick parameters
    ax.tick_params(axis='x', colors=axis_label_color, labelsize=14)
    ax.tick_params(axis='y', colors=axis_label_color, labelsize=14)

    # Customize the spines
    for spine in ax.spines.values():
        spine.set_edgecolor(spine_color)

    # Add legend
    ax.legend(
        loc='upper right', frameon=False, fontsize=16, prop=custom_font,
        labelcolor=axis_label_color
    )

    # Set the grid
    ax.grid(color=spine_color, alpha=0.3)

    # Save the plot as an SVG file with a transparent background
    plt.savefig(output_filename, format='svg', transparent=True)

    # Show the plot
    plt.show()

# Load the amplitude modification data and filter for the specified time interval
amp_folder = "amp_post"
amp_right_file = os.path.join(amp_folder, "RIGHT_PEC_F.TXT")
amp_left_file = os.path.join(amp_folder, "LEFT_PEC_F.TXT")

# Read and filter data for the specified time interval
amp_data = read_data_for_time_interval(amp_right_file, t_min, t_max)

# Plot the filtered data
plot_time_filtered_data(
    amp_data, "Thrust Force - $F_T$", "amplitude_modification_ft.svg"
)

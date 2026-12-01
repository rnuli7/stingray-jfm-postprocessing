import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from collections import defaultdict  # Ensure this import is present

# Function to convert RGB (0-255) to Matplotlib RGB format (0-1)
def rgb_to_mpl(rgb):
    return tuple(c / 255 for c in rgb)

# Color scheme for each case
color_specs = [
    (167, 148, 91),  # uniform
    (252, 159, 53),  # amp_mod
    (94, 89, 125),   # freq_mod
    (128, 38, 38)    # phase_mod
]
colors = [rgb_to_mpl(color) for color in color_specs]

# Font and axis customization
axis_label_color = rgb_to_mpl((249, 247, 246))  # Axis label color
spine_color = rgb_to_mpl((249, 247, 246))       # Spine color
font_path = "/Users/rnuli95/Library/Fonts/LibreBaskerville-Regular.ttf"
custom_font = fm.FontProperties(fname=font_path)

# Function to read and process data from a single file
def read_data(filename):
    if not os.path.exists(filename):
        print(f"Error: File {filename} does not exist.")
        return np.array([]), np.array([])

    data_by_N = defaultdict(lambda: {"t": [], "PWR_TOTAL": []})

    with open(filename, 'r') as file:
        buffer = []  # Buffer to hold incomplete lines
        for line in file:
            line = line.strip()
            if line:  # Ignore empty lines
                buffer.append(line)
                if len(buffer) == 2:  # Combine two lines into one complete record
                    combined_line = " ".join(buffer)
                    buffer = []  # Reset buffer

                    # Parse the combined line
                    values = combined_line.split()
                    if len(values) == 6:  # Expecting exactly 6 values
                        try:
                            n = int(values[0])
                            data_by_N[n]["t"].append(float(values[1]))
                            data_by_N[n]["PWR_TOTAL"].append(float(values[5]))
                        except ValueError:
                            continue

    # Combine all data
    t = []
    PWR_TOTAL = []
    for n in data_by_N:
        t.extend(data_by_N[n]["t"])
        PWR_TOTAL.extend(data_by_N[n]["PWR_TOTAL"])

    return np.array(t), np.array(PWR_TOTAL)

# Function to filter data within a specific time range
def filter_data(t, PWR_TOTAL, t_min, t_max):
    mask = (t >= t_min) & (t <= t_max)
    return t[mask], -PWR_TOTAL[mask]

# Function to divide data into bins and calculate averages
def bin_data(t, PWR_TOTAL, num_bins):
    bins = np.linspace(t.min(), t.max(), num_bins + 1)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    binned_averages = []
    for i in range(len(bins) - 1):
        mask = (t >= bins[i]) & (t < bins[i + 1])
        if np.any(mask):
            binned_averages.append(np.mean(PWR_TOTAL[mask]))
        else:
            binned_averages.append(0.0)
    return bin_centers, binned_averages

# Define folders and labels
folders = ["uniform_post", "amp_post", "freq_post", "phase_post"]
folder_labels = ["In-Line Swimming", "Amplitude Modification", "Frequency Modification", "Phase Modification"]

# Plot settings
plt.figure(figsize=(8, 6), facecolor='black')
ax = plt.gca()
ax.set_facecolor('black')

# Time range and bin settings
t_min, t_max = 0.5, 2.5
num_bins = 50

# Process and plot data for each folder
for idx, folder in enumerate(folders):
    filepath = os.path.join(folder, "POWER1.TXT")
    t, PWR_TOTAL = read_data(filepath)
    if t.size > 0:
        t /= 0.42  # Normalize time
        t_filtered, PWR_TOTAL_filtered = filter_data(t, PWR_TOTAL, t_min, t_max)
        if t_filtered.size > 0:
            bin_centers, binned_averages = bin_data(t_filtered, PWR_TOTAL_filtered, num_bins)
            plt.plot(bin_centers, binned_averages, label=f"{folder_labels[idx]}", color=colors[idx], marker='o')

# Customize plot appearance
plt.xlabel("$t/T$", fontproperties=custom_font, fontsize=22, color=axis_label_color)
plt.ylabel(r"$P_{req}$", fontproperties=custom_font, fontsize=22, color=axis_label_color)
#plt.title("Power Required to Perform Undulations", fontproperties=custom_font, fontsize=24, color=axis_label_color, pad=20)

# Create and customize the legend
legend = plt.legend(prop=custom_font, fontsize=16, loc="upper left", frameon=False)
for text in legend.get_texts():
    text.set_color(axis_label_color)  # Match legend text color to axis labels

plt.grid(True, linestyle='--', alpha=0.3)

# Customize axis and spines
ax.tick_params(colors=axis_label_color, labelsize=18)
for spine in ax.spines.values():
    spine.set_color(spine_color)

# Save and display the plot
plt.savefig('power_hist.svg', format='svg', transparent=False, facecolor='black')
plt.show()

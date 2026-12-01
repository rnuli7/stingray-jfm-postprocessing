import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from collections import defaultdict

# Function to convert RGB (0-255) to Matplotlib RGB format (0-1)
def rgb_to_mpl(rgb):
    return tuple(c / 255 for c in rgb)

# Function to read and average data from a single file
def read_and_average_data(filename):
    if not os.path.exists(filename):
        print(f"Error: File {filename} does not exist.")
        return np.array([]), np.array([])

    data_by_N = defaultdict(lambda: {
        "t": [], "PWR_X": [], "PWR_Y": [], "PWR_Z": [], "PWR_TOTAL": []
    })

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
                            t_value = float(values[1])
                            data_by_N[n]["t"].append(t_value)
                            data_by_N[n]["PWR_X"].append(float(values[2]))
                            data_by_N[n]["PWR_Y"].append(float(values[3]))
                            data_by_N[n]["PWR_Z"].append(float(values[4]))
                            data_by_N[n]["PWR_TOTAL"].append(float(values[5]))
                        except ValueError as e:
                            print(f"Skipping malformed line: {combined_line}, error: {e}")
                    else:
                        print(f"Skipping malformed line: {combined_line} (expected 6 values)")

    # Calculate averages for each unique N
    N_values = sorted(data_by_N.keys())
    t_avg = []
    PWR_TOTAL_avg = []

    for n in N_values:
        t_avg.append(np.mean(data_by_N[n]["t"]))
        PWR_TOTAL_avg.append(np.mean(data_by_N[n]["PWR_TOTAL"]))

    return np.array(t_avg), np.array(PWR_TOTAL_avg)

# Function to process multiple folders and extract PWR_TOTAL_total data
def process_folders(folders):
    results = {}

    for folder in folders:
        print(f"Processing folder: {folder}")

        # Define file path for POWER1.TXT
        file_total = os.path.join(folder, 'POWER1.TXT')

        # Read and average data
        t, PWR_TOTAL = read_and_average_data(file_total)

        # Normalize time
        t = t / 0.42 if len(t) > 0 else t

        # Store results with folder name as key
        results[folder] = (t, PWR_TOTAL)

    return results

# Function to compute time-averaged power for a specific range
def compute_time_averaged_power(data, t_min, t_max):
    t, PWR_TOTAL = data
    mask = (t >= t_min) & (t <= t_max)
    if np.any(mask):
        return np.mean(PWR_TOTAL[mask])
    return 0.0

# Custom RGB values for text and bounding box color
axis_label_color = rgb_to_mpl((249, 247, 246))

# Define folders to process
folders = ["uniform_post", "amp_post", "freq_post", "phase_post"]

# Process data from all folders
all_data = process_folders(folders)

# Custom names for the modifications (split across two lines)
folder_to_name = {
    "uniform_post": "In-Line\nSwimming",
    "amp_post": "Amplitude\nModification",
    "freq_post": "Frequency\nModification",
    "phase_post": "Phase\nModification"
}

# Time range for averaging
t_min, t_max = 0.5, 2.5

# Compute time-averaged power for each folder
averaged_powers = {}
for folder_name, data in all_data.items():
    averaged_powers[folder_to_name[folder_name]] = compute_time_averaged_power(data, t_min, t_max)

# Normalize by the custom name for uniform_post
uniform_avg = averaged_powers.get("In-Line\nSwimming", 1.0)  # Avoid division by zero
normalized_powers = {name: (power / uniform_avg) * 100 for name, power in averaged_powers.items()}

# Plotting the bar chart
plt.figure(figsize=(8, 6))
bars = plt.bar(normalized_powers.keys(), normalized_powers.values(), width=0.5, color="skyblue")

# Add values above the bars
for bar in bars:
    yval = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2, 
        yval + 1, 
        f"{yval:.2f}%", 
        ha='center', 
        va='bottom', 
        fontsize=16, 
        color=axis_label_color
    )

# Customize ticks and labels
plt.xticks(color=axis_label_color, fontsize=16)
plt.yticks(color=axis_label_color, fontsize=16)

# Set spines (bounding box) color
for spine in plt.gca().spines.values():
    spine.set_edgecolor(axis_label_color)

# Customize labels
plt.ylabel(r"$Pwr_{total}$ (%)", color=axis_label_color, fontsize=22)

# Grid for y-axis
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.savefig('power_comp.svg', format='svg', transparent=True)
plt.show()

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os

# Function to convert RGB (0-255) to Matplotlib RGB format (0-1)
def rgb_to_mpl(rgb):
    return tuple(c / 255 for c in rgb)

# Define the file names and the common variable names
file_names = [
    "uniform_post/KINEMATICS.TXT",
    "amp_post/KINEMATICS.TXT",
    "freq_post/KINEMATICS.TXT",
    "phase_post/KINEMATICS.TXT"
]
variables = ["t", "ax", "ay", "az", "aax", "aay", "aaz", "u", "v", "w", "omega_x", "omega_y", "omega_z", "x", "y", "z"]

# Define the RGB colors for each trajectory
color_specs = [
    (167, 148, 91),  # uniform
    (252, 159, 53),  # amp_mod
    (94, 89, 125),  # freq_mod
    (128, 38, 38)    # phase_mod
]

# Convert RGB colors to Matplotlib format
colors = [rgb_to_mpl(color) for color in color_specs]

# Custom RGB values for text and bounding box color
axis_label_color = 'white'
spine_color = 'white'

# Dictionary to store the variable data from each file
data = {var: [] for var in variables}

# Read each file and store columns into the corresponding variable lists
for file in file_names:
    file_data = np.loadtxt(file)
    for i, var in enumerate(variables):
        data[var].append(file_data[:, i])

# Define the sampling interval
interval = 0.005
sampled_times = np.arange(0, 1 + interval, interval)

# Calculate global axis limits
x_disp_all = []
z_disp_all = []
for i in range(len(file_names)):
    x = data["x"][i]
    z = data["z"][i]
    x0 = x[0]
    z0 = z[0]
    x_disp_all.extend(-(x - x0))
    z_disp_all.extend(-(z - z0))

x_min, x_max = min(x_disp_all), max(x_disp_all)
z_min, z_max = min(z_disp_all), max(z_disp_all)

# Function to create frames for animation
def plot_frame(frame_idx, output_folder="frames"):
    plt.figure(figsize=(8, 18), facecolor='black')  # Set figure background to black
    ax = plt.gca()
    ax.set_facecolor('black')  # Set axis background to black
    ax.grid(True, alpha=0.3, color='white')  # Transparent white grid lines

    for i in range(len(file_names)):
        t = data["t"][i]
        x = data["x"][i]
        z = data["z"][i]
        x0 = x[0]
        z0 = z[0]

        x_disp = -(x - x0)
        z_disp = -(z - z0)

        sampled_x = []
        sampled_z = []

        for sample_time in sampled_times[:frame_idx + 1]:
            closest_index = np.argmin(np.abs(t - sample_time))
            sampled_x.append(x_disp[closest_index])
            sampled_z.append(z_disp[closest_index])

        # Draw the trajectory up to the current frame
        plt.plot(sampled_z, sampled_x, color=colors[i], linewidth=2)

        # Mark the starting position
        plt.scatter(z_disp[0], x_disp[0], color='white', edgecolor='k', s=300, marker='^')

        # Mark the current position
        plt.scatter(sampled_z[-1], sampled_x[-1], color=colors[i], edgecolor='k', s=250, marker='o')

    # Set axis labels
    plt.xlabel('$z_0 - z$', fontsize=28, color=axis_label_color)
    plt.ylabel('$x_0 - x$', fontsize=28, color=axis_label_color)

    # Set axis limits
    plt.xlim(z_min, z_max)
    plt.ylim(x_min, x_max)

    # Customize the axis
    ax.tick_params(colors=axis_label_color, labelsize=18)
    ax.spines['top'].set_color(spine_color)
    ax.spines['bottom'].set_color(spine_color)
    ax.spines['left'].set_color(spine_color)
    ax.spines['right'].set_color(spine_color)

    # Save the frame
    output_filename = f"{output_folder}/frame_{frame_idx:03d}.png"
    plt.savefig(output_filename, format='png', dpi=300, transparent=False, facecolor='black')
    plt.close()

# Create all frames
output_folder = "frames"
os.makedirs(output_folder, exist_ok=True)
for frame_idx in range(len(sampled_times)):
    plot_frame(frame_idx)

print(f"Frames saved in the folder: {output_folder}")

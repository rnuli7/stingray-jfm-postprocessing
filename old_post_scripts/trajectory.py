import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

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
    (94, 89, 125),   # freq_mod
    (128, 38, 38)    # phase_mod
]

# Convert RGB colors to Matplotlib format
colors = [rgb_to_mpl(color) for color in color_specs]

# Specify the custom font path (update this path based on your system)
font_path = "/Users/rnuli95/Library/Fonts/LibreBaskerville-Regular.ttf"
custom_font = fm.FontProperties(fname=font_path)


# Custom RGB values for text and bounding box color (can be adjusted)
axis_label_color = rgb_to_mpl((249, 247, 246))  # White
title_color = rgb_to_mpl((249, 247, 246))       # White
spine_color = rgb_to_mpl((249, 247, 246))       # White

# Dictionary to store the variable data from each file
data = {var: [] for var in variables}

# Read each file and store columns into the corresponding variable lists
for file in file_names:
    file_data = np.loadtxt(file)
    for i, var in enumerate(variables):
        data[var].append(file_data[:, i])




# Function to plot the trajectory_comp figure
def plot_trajectory_comp(t_stop,iter):
    # Create all frames
    output_folder = "traj"
    os.makedirs(output_folder, exist_ok=True)

    # Create a taller figure with transparent background
    plt.figure(figsize=(8, 18), facecolor='black')
    ax = plt.gca()
    ax.set_facecolor('black')
    ax.grid(True, alpha=0.3)  # Transparent grid lines

    for i in range(len(file_names)):
    # Extract t, x, and z data for the current file
        t = data["t"][i]
        x = data["x"][i]
        z = data["z"][i]
        valid_indices = t <= t_stop
        t = t[valid_indices]
        x = x[valid_indices]
        z = z[valid_indices]

        if len(t) == 0:
            continue
        
        # Use the initial position as the reference (t = 0)
        x0 = x[0]
        z0 = z[0]

        # Calculate displacement from the initial position and apply 180-degree rotation
        x_disp = -(x - x0)
        z_disp = -(z - z0)

        # Define the time interval for sampling (0.02)
        interval = 0.02
        sampled_times = np.arange(0, 1 + interval, interval)  # From t = 0 to t = 1

        # Initialize lists for sampled positions
        sampled_x = []
        sampled_z = []

        # Collect the positions at each sampled time
        for sample_time in sampled_times:
            # Find the closest index in the time array
            closest_index = np.argmin(np.abs(t - sample_time))

            # Append the corresponding x and z positions
            sampled_x.append(x_disp[closest_index])
            sampled_z.append(z_disp[closest_index])

        # Mark the starting position with a white 'X' marker
        plt.scatter(z_disp[0], x_disp[0], color='white', edgecolor='k', s=150, marker='^', label='Starting Point')

        # Mark the ending position with a filled circle marker of the trajectory color
        plt.scatter(sampled_z[-1], sampled_x[-1], color=colors[i], edgecolor='k', s=100, marker='o', label='Ending Point')

        # Draw arrows between consecutive sampled points with a small gap
        for j in range(len(sampled_x) - 1):
            # Starting point (s_n)
            start_x = sampled_x[j]
            start_z = sampled_z[j]

            # Ending point (s_{n+1})
            end_x = sampled_x[j + 1]
            end_z = sampled_z[j + 1]

            # Calculate the displacement vector (s_{n+1} - s_n)
            ds_x = end_x - start_x
            ds_z = end_z - start_z

            # Shorten the arrow by 10% to create a gap
            shorten_factor = 0.9
            ds_x *= shorten_factor
            ds_z *= shorten_factor

            # Plot the arrow with a fixed arrowhead size and a small gap
            plt.quiver(
                start_z, start_x,  # Starting point of the arrow
                ds_z, ds_x,        # Shortened displacement vector
                color=colors[i],
                angles='xy',
                scale_units='xy',
                scale=1,
                width=0.005,
                headlength=2,
                headaxislength=2
            )

        # Set axis label colors
        plt.xlabel('$z_0 - z$', fontproperties=custom_font, color=axis_label_color, fontsize=22)
        plt.ylabel('$x_0 - x$', fontproperties=custom_font, color=axis_label_color, fontsize=22)
        #plt.title('Trajectory of Center of Mass (COM) in $X-Z$ Plane', fontproperties=custom_font, color=title_color, fontsize=18,pad=20)

        # Set axis tick colors and spine colors
        ax.tick_params(colors=axis_label_color, labelsize=18)
        ax.spines['top'].set_color(spine_color)
        ax.spines['bottom'].set_color(spine_color)
        ax.spines['left'].set_color(spine_color)
        ax.spines['right'].set_color(spine_color)


        # Add legend for starting and ending markers
        legend_handles = [
            plt.Line2D([], [], color='white', marker='^', markersize=12, linestyle='None', label='Starting Point'),
            plt.Line2D([], [], color='gray', marker='o', markersize=12, linestyle='None', label='Ending Point')
        ]
        legend = plt.legend(handles=legend_handles, prop=custom_font, frameon=False, fontsize=35, loc='upper left')

        for text in legend.get_texts():
            text.set_color(spine_color)
        
        # Save the plot as a vector image (SVG format)
        output_filename = f"{output_folder}/frame_{iter:03d}.png"
        plt.savefig(output_filename, format='png', dpi=300, transparent=False, facecolor='black')


# Generate plots for t_stop values that are multiples of 0.005
t_stop_values = np.arange(0, 1.005, 0.005)
iter = 0
for t_stop in t_stop_values:
    iter = iter+1 
    plot_trajectory_comp(t_stop,iter)

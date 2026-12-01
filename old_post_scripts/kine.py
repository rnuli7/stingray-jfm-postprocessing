import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.gridspec as gridspec
from scipy.signal import savgol_filter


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

key = [1, 1, 1, 0]  # Update this key to toggle transparency

# Convert RGB colors to Matplotlib format
colors = [rgb_to_mpl(color) for color in color_specs]

# Custom RGB values for text and bounding box color (can be adjusted)
axis_label_color = rgb_to_mpl((249, 247, 246))  # White
title_color = rgb_to_mpl((249, 247, 246))       # White
spine_color = rgb_to_mpl((249, 247, 246))       # White

# Specify the custom font path (update this path based on your system)
font_path = "/Users/rnuli95/Library/Fonts/LibreBaskerville-Regular.ttf"  # Example for macOS
custom_font = fm.FontProperties(fname=font_path)

# Dictionary to store the variable data from each file
data = {var: [] for var in variables}

# Read each file and store columns into the corresponding variable lists
for file in file_names:
    # Load data from the file
    file_data = np.loadtxt(file)

    # Store each column in the corresponding variable list
    for i, var in enumerate(variables):
        data[var].append(file_data[:, i])

# Create a taller figure with transparent background
plt.figure(figsize=(8, 18), facecolor='none')
ax = plt.gca()
ax.set_facecolor('none')
ax.grid(True, alpha=0.3)  # Transparent grid lines

# Loop through each file and plot the connecting arrows
for i in range(len(file_names)):
    alpha_value = 0.5 if key[i] else 1

    # Extract t, x, and z data for the current file
    t = data["t"][i]
    x = data["x"][i]
    z = data["z"][i]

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
    plt.scatter(z_disp[0], x_disp[0], color='white', edgecolor='k', s=150, marker='^', alpha=alpha_value, label='Starting Point')

    # Mark the ending position with a filled circle marker of the trajectory color
    plt.scatter(sampled_z[-1], sampled_x[-1], color=colors[i], edgecolor='k', s=100, marker='o', alpha=alpha_value, label='Ending Point')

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
            alpha=alpha_value,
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
legend = plt.legend(handles=legend_handles, prop=custom_font, frameon=False, fontsize=20, loc='upper left')

for text in legend.get_texts():
    text.set_color(spine_color)

# Save the plot as a vector image (SVG format)
output_filename = "trajectory_comp_phase.svg"
plt.savefig(output_filename, format='svg', transparent=True)

# Display the plot
plt.show()

# Create a new figure for plotting u vs t
plt.figure(figsize=(8, 6), facecolor='none')
ax_u_t = plt.gca()
ax_u_t.set_facecolor('none')
ax_u_t.grid(True, alpha=0.3)

# # Add a white dotted line at y = 1
# ax_u_t.axhline(y=1, color='white', linestyle='--', linewidth=1.5)

# Plot 'u' vs 't' for each dataset with the existing color scheme
for i, color in enumerate(colors):
    ax_u_t.plot((data["t"][i])/0.42, -data["u"][i], color=color, label=file_names[i].split('/')[0], linewidth=3)

# Set labels and title
ax_u_t.set_xlabel('$t/T$', fontproperties=custom_font, color=axis_label_color, fontsize=22)
ax_u_t.set_ylabel(r'$|u| \; (L\ s^{-1})$', fontproperties=custom_font, color=axis_label_color, fontsize=22)
#ax_u_t.set_title('Forward Velocity Comparision', fontproperties=custom_font, color=title_color, fontsize=18, pad=20)

# Set axis tick colors and spine colors
ax_u_t.tick_params(colors=axis_label_color, labelsize=18)
ax_u_t.spines['top'].set_color(spine_color)
ax_u_t.spines['bottom'].set_color(spine_color)
ax_u_t.spines['left'].set_color(spine_color)
ax_u_t.spines['right'].set_color(spine_color)

# Add legend
#ax_u_t.legend(prop=custom_font, frameon=False, fontsize=14)

output_filename = "u_comp.svg"
plt.savefig(output_filename, format='svg', transparent=True)

# Display the plot
plt.show()


# Create a new figure for plotting v vs t
plt.figure(figsize=(8, 6), facecolor='none')
ax_u_t = plt.gca()
ax_u_t.set_facecolor('none')
ax_u_t.grid(True, alpha=0.3)

# Plot 'v' vs 't' for each dataset with the existing color scheme
for i, color in enumerate(colors):
    ax_u_t.plot((data["t"][i])/0.42, data["v"][i], color=color, label=file_names[i].split('/')[0], linewidth=3)

# Set labels and title
ax_u_t.set_xlabel('$t/T$', fontproperties=custom_font, color=axis_label_color, fontsize=22)
ax_u_t.set_ylabel(r'$v$ \; $(Ls^{-1})$', fontproperties=custom_font, color=axis_label_color, fontsize=22)
#ax_u_t.set_title('Vertical Velocity Comparision', fontproperties=custom_font, color=title_color, fontsize=18, pad=20)

# Set axis tick colors and spine colors
ax_u_t.tick_params(colors=axis_label_color, labelsize=18)
ax_u_t.spines['top'].set_color(spine_color)
ax_u_t.spines['bottom'].set_color(spine_color)
ax_u_t.spines['left'].set_color(spine_color)
ax_u_t.spines['right'].set_color(spine_color)

# Add legend
#ax_u_t.legend(prop=custom_font, frameon=False, fontsize=14)

output_filename = "v_comp.svg"
plt.savefig(output_filename, format='svg', transparent=True)

# Display the plot
plt.show()

# Create a new figure for plotting v vs t
plt.figure(figsize=(8, 6), facecolor='none')
ax_u_t = plt.gca()
ax_u_t.set_facecolor('none')
ax_u_t.grid(True, alpha=0.3)

# Plot 'v' vs 't' for each dataset with the existing color scheme
for i, color in enumerate(colors):
    ax_u_t.plot((data["t"][i])/0.42, data["w"][i], color=color, label=file_names[i].split('/')[0], linewidth=3)

# Set labels and title
ax_u_t.set_xlabel('$t/T$', fontproperties=custom_font, color=axis_label_color, fontsize=22)
ax_u_t.set_ylabel(r'$w$ \; $(Ls^{-1})$', fontproperties=custom_font, color=axis_label_color, fontsize=22)
#ax_u_t.set_title('Z Velocity Comparision', fontproperties=custom_font, color=title_color, fontsize=18, pad=20)

# Set axis tick colors and spine colors
ax_u_t.tick_params(colors=axis_label_color, labelsize=18)
ax_u_t.spines['top'].set_color(spine_color)
ax_u_t.spines['bottom'].set_color(spine_color)
ax_u_t.spines['left'].set_color(spine_color)
ax_u_t.spines['right'].set_color(spine_color)

# Add legend
#ax_u_t.legend(prop=custom_font, frameon=False, fontsize=14)

output_filename = "w_comp.svg"
plt.savefig(output_filename, format='svg', transparent=True)

# Display the plot
plt.show()


# Create a new figure for plotting omega_x vs t
plt.figure(figsize=(8, 6), facecolor='none')
ax_u_t = plt.gca()
ax_u_t.set_facecolor('none')
ax_u_t.grid(True, alpha=0.3)

# Plot 'v' vs 't' for each dataset with the existing color scheme
for i, color in enumerate(colors):
    ax_u_t.plot((data["t"][i])/0.42, data["omega_x"][i], color=color, label=file_names[i].split('/')[0], linewidth=3)

# Set labels and title
ax_u_t.set_xlabel('$t/T$', fontproperties=custom_font, color=axis_label_color, fontsize=22)
ax_u_t.set_ylabel(r'$\omega_x$ \; $(s^{-1})$', fontproperties=custom_font, color=axis_label_color, fontsize=22)
#ax_u_t.set_title('Z Velocity Comparision', fontproperties=custom_font, color=title_color, fontsize=18, pad=20)

# Set axis tick colors and spine colors
ax_u_t.tick_params(colors=axis_label_color, labelsize=18)
ax_u_t.spines['top'].set_color(spine_color)
ax_u_t.spines['bottom'].set_color(spine_color)
ax_u_t.spines['left'].set_color(spine_color)
ax_u_t.spines['right'].set_color(spine_color)

# Add legend
#ax_u_t.legend(prop=custom_font, frameon=False, fontsize=14)

output_filename = "omega_x_comp.svg"
plt.savefig(output_filename, format='svg', transparent=True)

# Display the plot
plt.show()


# Create a new figure for plotting omega_y vs t
plt.figure(figsize=(8, 6), facecolor='none')
ax_u_t = plt.gca()
ax_u_t.set_facecolor('none')
ax_u_t.grid(True, alpha=0.3)

# Plot 'v' vs 't' for each dataset with the existing color scheme
for i, color in enumerate(colors):
    ax_u_t.plot((data["t"][i])/0.42, data["omega_y"][i], color=color, label=file_names[i].split('/')[0], linewidth=3)

# Set labels and title
ax_u_t.set_xlabel('$t/T$', fontproperties=custom_font, color=axis_label_color, fontsize=22)
ax_u_t.set_ylabel(r'$\omega_y$ \; $(s^{-1})$', fontproperties=custom_font, color=axis_label_color, fontsize=22)
#ax_u_t.set_title('Z Velocity Comparision', fontproperties=custom_font, color=title_color, fontsize=18, pad=20)

# Set axis tick colors and spine colors
ax_u_t.tick_params(colors=axis_label_color, labelsize=18)
ax_u_t.spines['top'].set_color(spine_color)
ax_u_t.spines['bottom'].set_color(spine_color)
ax_u_t.spines['left'].set_color(spine_color)
ax_u_t.spines['right'].set_color(spine_color)

# Add legend
#ax_u_t.legend(prop=custom_font, frameon=False, fontsize=14)

output_filename = "omega_y_comp.svg"
plt.savefig(output_filename, format='svg', transparent=True)

# Display the plot
plt.show()

# Create a new figure for plotting smoothed curvature vs t (after t > 0.1)
plt.figure(figsize=(8, 6), facecolor='none')
ax_curvature = plt.gca()
ax_curvature.set_facecolor('none')
ax_curvature.grid(True, alpha=0.3)

# Loop through each file and calculate the smoothed curvature
for i, color in enumerate(colors):
    # Extract t, u, w, ax, and az data for the current file
    t = data["t"][i]
    u = data["u"][i]
    w = data["w"][i]
    ax = data["ax"][i]
    az = data["az"][i]

    # Filter data for t > 0.1
    valid_indices = t > 0.1
    t_filtered = t[valid_indices]
    u_filtered = u[valid_indices]
    w_filtered = w[valid_indices]
    ax_filtered = ax[valid_indices]
    az_filtered = az[valid_indices]

    # Calculate the curvature using the formula
    curvature_filtered = (u_filtered * az_filtered - w_filtered * ax_filtered) / (u_filtered**2 + w_filtered**2)**1.5

    # Apply Savitzky-Golay filter for smoothing (window size 51, polynomial order 3)
    curvature_smoothed = savgol_filter(curvature_filtered, window_length=51, polyorder=3)

    # Plot the smoothed curvature vs t with the existing color scheme
    ax_curvature.plot(t_filtered / 0.42, curvature_smoothed, color=color, label=file_names[i].split('/')[0], linewidth=2)

# Set labels and title
ax_curvature.set_xlabel('$t/T$', fontproperties=custom_font, color=axis_label_color, fontsize=22)
ax_curvature.set_ylabel(r'Curvature $(\kappa)$ in $L^{-1}$', fontproperties=custom_font, color=axis_label_color, fontsize=22)

# Set axis tick colors and spine colors
ax_curvature.tick_params(colors=axis_label_color, labelsize=18)
ax_curvature.spines['top'].set_color(spine_color)
ax_curvature.spines['bottom'].set_color(spine_color)
ax_curvature.spines['left'].set_color(spine_color)
ax_curvature.spines['right'].set_color(spine_color)

# Add legend
#ax_curvature.legend(prop=custom_font, frameon=False, fontsize=14)

# Save the plot as a vector image (SVG format)
output_filename = "curvature.svg"
plt.savefig(output_filename, format='svg', transparent=True)

# Display the plot
plt.show()






# # Create a new figure for plotting u vs t
# plt.figure(figsize=(8, 6), facecolor='none')
# ax_u_t = plt.gca()
# ax_u_t.set_facecolor('none')
# ax_u_t.grid(True, alpha=0.3)

# # # Add a white dotted line at y = 1
# # ax_u_t.axhline(y=1, color='white', linestyle='--', linewidth=1.5)

# # Plot 'u' vs 't' for each dataset with the existing color scheme
# for i, color in enumerate(colors):
#     ax_u_t.plot((data["t"][i])/0.42, -data["ax"][i], color=color, label=file_names[i].split('/')[0], linewidth=3)

# # Set labels and title
# ax_u_t.set_xlabel('$t/T$', fontproperties=custom_font, color=axis_label_color, fontsize=22)
# ax_u_t.set_ylabel(r'$|a_x| \; (L\ s^{-1})$', fontproperties=custom_font, color=axis_label_color, fontsize=22)
# #ax_u_t.set_title('Forward Velocity Comparision', fontproperties=custom_font, color=title_color, fontsize=18, pad=20)

# # Set axis tick colors and spine colors
# ax_u_t.tick_params(colors=axis_label_color, labelsize=18)
# ax_u_t.spines['top'].set_color(spine_color)
# ax_u_t.spines['bottom'].set_color(spine_color)
# ax_u_t.spines['left'].set_color(spine_color)
# ax_u_t.spines['right'].set_color(spine_color)

# # Add legend
# #ax_u_t.legend(prop=custom_font, frameon=False, fontsize=14)

# output_filename = "a_x_comp.svg"
# plt.savefig(output_filename, format='svg', transparent=True)

# # Display the plot
# plt.show()


# # Create a new figure for plotting v vs t
# plt.figure(figsize=(8, 6), facecolor='none')
# ax_u_t = plt.gca()
# ax_u_t.set_facecolor('none')
# ax_u_t.grid(True, alpha=0.3)

# # Plot 'v' vs 't' for each dataset with the existing color scheme
# for i, color in enumerate(colors):
#     ax_u_t.plot((data["t"][i])/0.42, data["ay"][i], color=color, label=file_names[i].split('/')[0], linewidth=3)

# # Set labels and title
# ax_u_t.set_xlabel('$t/T$', fontproperties=custom_font, color=axis_label_color, fontsize=22)
# ax_u_t.set_ylabel(r'$a_y$ \; $(Ls^{-1})$', fontproperties=custom_font, color=axis_label_color, fontsize=22)
# #ax_u_t.set_title('Vertical Velocity Comparision', fontproperties=custom_font, color=title_color, fontsize=18, pad=20)

# # Set axis tick colors and spine colors
# ax_u_t.tick_params(colors=axis_label_color, labelsize=18)
# ax_u_t.spines['top'].set_color(spine_color)
# ax_u_t.spines['bottom'].set_color(spine_color)
# ax_u_t.spines['left'].set_color(spine_color)
# ax_u_t.spines['right'].set_color(spine_color)

# # Add legend
# #ax_u_t.legend(prop=custom_font, frameon=False, fontsize=14)

# output_filename = "a_y_comp.svg"
# plt.savefig(output_filename, format='svg', transparent=True)

# # Display the plot
# plt.show()

# # Create a new figure for plotting v vs t
# plt.figure(figsize=(8, 6), facecolor='none')
# ax_u_t = plt.gca()
# ax_u_t.set_facecolor('none')
# ax_u_t.grid(True, alpha=0.3)

# # Plot 'v' vs 't' for each dataset with the existing color scheme
# for i, color in enumerate(colors):
#     ax_u_t.plot((data["t"][i])/0.42, data["az"][i], color=color, label=file_names[i].split('/')[0], linewidth=3)

# # Set labels and title
# ax_u_t.set_xlabel('$t/T$', fontproperties=custom_font, color=axis_label_color, fontsize=22)
# ax_u_t.set_ylabel(r'$a_z$ \; $(Ls^{-1})$', fontproperties=custom_font, color=axis_label_color, fontsize=22)
# #ax_u_t.set_title('Z Velocity Comparision', fontproperties=custom_font, color=title_color, fontsize=18, pad=20)

# # Set axis tick colors and spine colors
# ax_u_t.tick_params(colors=axis_label_color, labelsize=18)
# ax_u_t.spines['top'].set_color(spine_color)
# ax_u_t.spines['bottom'].set_color(spine_color)
# ax_u_t.spines['left'].set_color(spine_color)
# ax_u_t.spines['right'].set_color(spine_color)

# # Add legend
# #ax_u_t.legend(prop=custom_font, frameon=False, fontsize=14)

# output_filename = "a_z_comp.svg"
# plt.savefig(output_filename, format='svg', transparent=True)

# # Display the plot
# plt.show()

# Function to bin and average data
def bin_and_average(t, data, num_bins):
    """
    Divide the data into specified number of bins and calculate the average
    for each bin.
    
    Parameters:
    - t (array): Time array
    - data (array): Acceleration data array (ax, ay, az)
    - num_bins (int): Number of bins
    
    Returns:
    - bin_times (array): Averaged time values for each bin
    - bin_data (array): Averaged data values for each bin
    """
    # Define bin edges
    bin_edges = np.linspace(t.min(), t.max(), num_bins + 1)
    
    # Initialize arrays for bin times and data
    bin_times = []
    bin_data = []
    
    # Loop through each bin
    for i in range(num_bins):
        # Find indices for the current bin
        bin_mask = (t >= bin_edges[i]) & (t < bin_edges[i + 1])
        
        # Calculate average time and data for the bin
        if bin_mask.any():  # Ensure there is data in the bin
            bin_times.append(t[bin_mask].mean())
            bin_data.append(data[bin_mask].mean())
    
    return np.array(bin_times), np.array(bin_data)

# Specify the number of bins
num_bins = 200

# Create plots for ax, ay, and az
for var, label, output_file in zip(
    ["aax", "aay", "az"],
    [r'$|a_x| \; (L\ s^{-2})$', r'$a_y \; (L\ s^{-2})$', r'$a_z \; (L\ s^{-2})$'],
    ["filtered_ax_bins.svg", "filtered_ay_bins.svg", "filtered_az_bins.svg"]
):
    plt.figure(figsize=(8, 6), facecolor='none')
    ax = plt.gca()
    ax.set_facecolor('none')
    ax.grid(True, alpha=0.3)

    for i, color in enumerate(colors):
        # Filter data for t > 0.02
        t = data["t"][i]
        raw_data = data[var][i]
        valid_indices = (t > 0.02) & (t < 0.84)
        t_filtered = t[valid_indices]
        raw_data_filtered = raw_data[valid_indices]

        # Calculate overall average for the filtered data
        overall_avg = raw_data_filtered.mean()

        # Calculate standard deviation
        std_dev = np.sqrt(np.mean((raw_data_filtered - overall_avg) ** 2))

        # Bin and average the filtered data
        bin_times, bin_data = bin_and_average(t_filtered, raw_data_filtered, num_bins)

        # Plot the binned data as a transparent solid line
        ax.plot(bin_times / 0.42, bin_data, color=color, alpha=1, label='_nolegend_', linewidth=2)

        # # Plot the overall average as an opaque horizontal dashed line
        # ax.axhline(y=overall_avg, color=color, linestyle='--', linewidth=3)

        # Display the standard deviation as text on the plot
        text_x = bin_times.max() / 0.42  # Place the text at the end of the time axis
        text_y = overall_avg + std_dev  # Offset text above the average line
        ax.text(
            text_x, text_y,
            f'$\sigma = {std_dev:.2f}$',
            color=color,
            fontproperties=custom_font,
            fontsize=16,
            verticalalignment='bottom',
            horizontalalignment='right'
        )

    # Add labels and styling
    ax.set_xlabel('$t/T$', fontproperties=custom_font, color=axis_label_color, fontsize=22)
    ax.set_ylabel(label, fontproperties=custom_font, color=axis_label_color, fontsize=22)
    ax.tick_params(colors=axis_label_color, labelsize=18)
    ax.spines['top'].set_color(spine_color)
    ax.spines['bottom'].set_color(spine_color)
    ax.spines['left'].set_color(spine_color)
    ax.spines['right'].set_color(spine_color)

    # # Add a simplified legend
    # ax.legend(
    #     ['Instantaneous Acceleration', r'$\bar{a_z}$'],
    #     prop=custom_font, frameon=False, fontsize=14, loc='upper left'
    # )

    # Save the plot
    plt.savefig(output_file, format='svg', transparent=True)
    plt.show()

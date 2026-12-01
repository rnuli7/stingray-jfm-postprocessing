import matplotlib.gridspec as gridspec

# Create a figure and specify gridspec layout
fig = plt.figure(figsize=(16, 12), facecolor='none')
gs = gridspec.GridSpec(2, 2, width_ratios=[2, 1], height_ratios=[1, 1], wspace=0.3, hspace=0.3)

# Left column: Quiver plot for trajectory (occupying the entire left side)
ax_left = fig.add_subplot(gs[:, 0])
ax_left.set_facecolor('none')
ax_left.grid(True, alpha=0.3)

# Plot the trajectory using quiver
for i, color in enumerate(colors):
    sampled_x = data["x"][i][::10]  # Downsample for clarity
    sampled_z = data["z"][i][::10]

    # Plot starting and ending points
    ax_left.plot(sampled_z[0], sampled_x[0], marker='^', color='white', markersize=10, label='Starting Point')
    ax_left.plot(sampled_z[-1], sampled_x[-1], marker='o', color='gray', markersize=10, label='Ending Point')

    # Draw quiver arrows for trajectory
    for j in range(len(sampled_x) - 1):
        start_x = sampled_x[j]
        start_z = sampled_z[j]
        end_x = sampled_x[j + 1]
        end_z = sampled_z[j + 1]

        ds_x = (end_x - start_x) * 0.9  # Shortened vector
        ds_z = (end_z - start_z) * 0.9

        ax_left.quiver(start_z, start_x, ds_z, ds_x, color=color, angles='xy', scale_units='xy', scale=1, width=0.005)

# Set labels and title for trajectory plot
ax_left.set_xlabel('$z - z_0$', fontproperties=custom_font, color=axis_label_color, fontsize=16)
ax_left.set_ylabel('$x - x_0$', fontproperties=custom_font, color=axis_label_color, fontsize=16)
ax_left.set_title('Trajectory of Center of Mass (COM) in $X-Z$ Plane', fontproperties=custom_font, color=title_color, fontsize=18, pad=20)
ax_left.legend(prop=custom_font, frameon=False, fontsize=14)

# Top-right plot: Forward Velocity (u vs t)
ax_top_right = fig.add_subplot(gs[0, 1])
ax_top_right.set_facecolor('none')
ax_top_right.grid(True, alpha=0.3)

# Plot 'u' vs 't'
for i, color in enumerate(colors):
    ax_top_right.plot(data["t"][i], data["u"][i], color=color, linewidth=2.5)
ax_top_right.axhline(y=1, color='white', linestyle='--', linewidth=1.5, label='$y = 1$')
ax_top_right.set_xlabel('$t/T$', fontproperties=custom_font, color=axis_label_color, fontsize=16)
ax_top_right.set_ylabel('$u^*$', fontproperties=custom_font, color=axis_label_color, fontsize=16)
ax_top_right.set_title('Forward Velocity Comparison', fontproperties=custom_font, color=title_color, fontsize=18, pad=20)
ax_top_right.legend(prop=custom_font, frameon=False, fontsize=14)

# Bottom-right plot: Z Velocity (w vs t)
ax_bottom_right = fig.add_subplot(gs[1, 1])
ax_bottom_right.set_facecolor('none')
ax_bottom_right.grid(True, alpha=0.3)

# Plot 'w' vs 't'
for i, color in enumerate(colors):
    ax_bottom_right.plot(data["t"][i], data["w"][i], color=color, linewidth=2.5)
ax_bottom_right.set_xlabel('$t/T$', fontproperties=custom_font, color=axis_label_color, fontsize=16)
ax_bottom_right.set_ylabel('$w^*$', fontproperties=custom_font, color=axis_label_color, fontsize=16)
ax_bottom_right.set_title('Z Velocity Comparison', fontproperties=custom_font, color=title_color, fontsize=18, pad=20)
ax_bottom_right.legend(prop=custom_font, frameon=False, fontsize=14)

# Adjust layout for better spacing
fig.tight_layout(pad=3.0)

# Display the entire figure
plt.show()

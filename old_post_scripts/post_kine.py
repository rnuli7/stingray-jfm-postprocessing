import numpy as np
import matplotlib.pyplot as plt
import os

def read_time_series_data(file_path):
    """
    Read time series data from a text file. The file should have two columns: time and value.
    """
    data = np.loadtxt(file_path)
    t = data[:, 0]
    values = 1.24177 - data[:, 13]
    return t, values

def plot_time_series_with_history(t, data, output_dir):
    """
    Plot time series data with history in the background.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    num_steps = len(t)
    for i in range(num_steps):
        # Check if t[i] is close to a multiple of 0.005
        if np.isclose(t[i] % 0.005, 0, atol=1e-6):
            plt.figure(figsize=(10, 6))
            ax = plt.gca()

            # Set the background color of the figure and the axes
            ax.set_facecolor('black')
            plt.gcf().set_facecolor('black')

            # Plot the entire history with transparency
            plt.plot(t/0.41928, data, color='gray', alpha=0.3)
            
            # Plot the current time step with full opacity
            plt.plot(t[:i+1]/0.41928, data[:i+1], color='blue', alpha=1.0, label='History')
            
            # Mark the current position with a red dot
            plt.scatter(t[i]/0.41928, data[i], color='red', zorder=5, label='Instantaneous Displacement')
            
            # Set the title and labels to white color for visibility
            plt.title(f'X Displacement at $t^*$ =  {t[i]/0.41928:.3f}', color='white') 
            plt.xlabel('$t^*$', color='white')
            plt.ylabel('$x_c$ - $x_i$', color='white') 
            
            # Change the color of the legend text and the legend background
            legend = plt.legend()
            plt.setp(legend.get_texts(), color='white')
            legend.get_frame().set_facecolor('black')
            legend.get_frame().set_edgecolor('white')
            
            # Set the color of the tick labels
            ax.tick_params(axis='x', colors='white')
            ax.tick_params(axis='y', colors='white')
            
            # Set
            # Set the color of the axis spines to white
            ax.spines['bottom'].set_color('white')
            ax.spines['top'].set_color('white')
            ax.spines['left'].set_color('white')
            ax.spines['right'].set_color('white')
            
            # Calculate the quotient
            quotient = int(np.round(t[i] / 0.005))
            
            output_path = os.path.join(output_dir, f"frame_{quotient:04d}.png")
            plt.savefig(output_path,dpi=600)
            plt.close()

if __name__ == "__main__":
    file_path = 'full_dof_kine.txt'  # Path to your text file
    output_dir = "time_series_frames"
    
    t, data = read_time_series_data(file_path)
    plot_time_series_with_history(t, data, output_dir)
    print(f"Frames saved in directory: {output_dir}")

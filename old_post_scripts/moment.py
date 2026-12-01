import re
import matplotlib.pyplot as plt

def process_file(filename):
    data = {}
    with open(filename, 'r') as file:
        previous_line = ""
        for line in file:
            if line.strip().startswith('********'):
                # Concatenate continuation line to the previous line
                previous_line += line.strip().replace('********', '')
            else:
                if previous_line:
                    # Process the concatenated line
                    parts = re.split(r'\s+', previous_line.strip())
                    iteration = int(parts[0])
                    if iteration not in data:
                        data[iteration] = list(map(float, parts[1:]))
                previous_line = line.strip()

        # Process the last line if there's no continuation
        if previous_line:
            parts = re.split(r'\s+', previous_line.strip())
            iteration = int(parts[0])
            if iteration not in data:
                data[iteration] = list(map(float, parts[1:]))
                
    return data

def main():
    filenames = ['uniform_post/MOMENT1.TXT','freq_post/MOMENT1.TXT']
    label_plot = ['Uniform Swimming','Frequency Modification']
    combined_data = []
    variable_names = ["N", "t", "$M_x$", "$M_y$", "$M_z$"]  

    # Process files and collect data
    for filename in filenames:
        file_data = process_file(filename)
        combined_data.append(file_data)

    # Select a variable to plot, e.g., the second variable (index 1 for time)
    variable_index = 2 # Example: plotting $M_y$

    # Define iteration range to filter
    min_iteration = 200
    max_iteration = 10000

    # Filter data for selected range
    for i in range(len(combined_data)):
        combined_data[i] = {k: v for k, v in combined_data[i].items() if min_iteration <= k <= max_iteration}

    # Create the plot
    plt.figure(figsize=(10, 6), dpi=150)
    
    # Plot data from both files on the same graph
    for i, data in enumerate(combined_data):
        iterations = sorted(data.keys())
        values = [data[it][variable_index] for it in iterations]  # Variable values (e.g., $M_y$)
        values_t = [data[it][0] for it in iterations]  # Time values (assuming time is in column 0)
        plt.plot(values_t, values, label=label_plot[i])

    # Set up labels and title
    plt.xlabel('$t^*$')  # Time
    plt.ylabel(variable_names[variable_index+1])  # Selected variable (e.g., $M_y$)
    plt.title(f'{variable_names[variable_index+1]} vs $t^*$')

    # Add legend and grid
    plt.legend()
    plt.grid(True)

    plt.savefig("mom_comp.png", dpi=300, bbox_inches='tight')
    # Display the plot
    plt.show()

if __name__ == "__main__":
    main()

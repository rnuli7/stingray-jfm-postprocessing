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
                    iteration = int(float(parts[0]))  # Convert to float first
                    if iteration not in data:
                        data[iteration] = list(map(float, parts[1:]))
                previous_line = line.strip()

        # Process the last line if there's no continuation
        if previous_line:
            parts = re.split(r'\s+', previous_line.strip())
            iteration = int(float(parts[0]))  # Convert to float first
            if iteration not in data:
                data[iteration] = list(map(float, parts[1:]))

    return data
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
    filenames = ['uniform/FORCE1.TXT', 'freq/FORCE1.TXT']
    label_plot = ['Base Case', 'Frequency Modification']
    combined_data = []
    variable_names = ["N", "t", "px","dragx","totalx", "py","dragy","totaly", "pz","dragz","totalz"]

    for filename in filenames:
        file_data = process_file(filename)
        combined_data.append(file_data)

    # Select a variable to plot, e.g., the second variable (index 1)
    variable_index = 0

    max_iteration = 3000
    for i in range(len(combined_data)):
        combined_data[i] = {k: v for k, v in combined_data[i].items() if k <= max_iteration}

    # Plot the data
    plt.figure(figsize=(10, 6))
    for i, data in enumerate(combined_data):
        iterations = sorted(data.keys())
        time_values = [data[it][0] for it in iterations]  # Extracting time as the first variable
        values = [data[it][variable_index] for it in iterations]
        plt.plot(time_values, values, label= label_plot[i])

    plt.xlabel('Time')  # Change x-label to Time
    plt.ylabel(variable_names[variable_index+1])
    plt.title(f'{variable_names[variable_index]} vs Time')  # Change title to reflect time
    plt.legend()
    plt.grid(True)
    plt.show()
    filenames = ['uniform/FORCE1.TXT', 'freq/FORCE1.TXT'] 
    label_plot = ['Base Case', 'Frequency Modification']
    combined_data = []
    variable_names = ["N", "t", "px","dragx","totalx", "py","dragy","totaly", "pz","dragz","totalz"]

    for filename in filenames:
        file_data = process_file(filename)
        combined_data.append(file_data)

    # Select a variable to plot, e.g., the second variable (index 1)
    variable_index = 0

    max_iteration = 3000
    for i in range(len(combined_data)):
        combined_data[i] = {k: v for k, v in combined_data[i].items() if k <= max_iteration}

    # Plot the data
    plt.figure(figsize=(10, 6))
    for i, data in enumerate(combined_data):
        iterations = sorted(data.keys())
        values = [data[it][variable_index] for it in iterations]
        plt.plot(iterations, values, label= label_plot[i])

    plt.xlabel('Iteration')
    plt.ylabel(variable_names[variable_index+1])
    plt.title(f'{variable_names[variable_index+1]} vs Iteration')
    plt.legend()
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    main()

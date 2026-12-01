import pandas as pd
import matplotlib.pyplot as plt

# Define the folder paths (update these with your local folder paths)
folders = ["uniform_post", "amp_post", "freq_post", "phase_post"]
file_name = "MOMENT1.TXT"

# Define column names
columns = ["N", "t", "Mx", "My", "Mz"]

# Initialize a list to store data for plotting
data_list = []

# Loop through each folder, read the file, and process the data
for folder in folders:
    file_path = f"{folder}/{file_name}"  # Construct the full file path

    # Read the data file
    data = pd.read_csv(file_path, delim_whitespace=True, names=columns, header=None)

    # Group by time-step "t" and calculate the mean for "Mx", "My", and "Mz"
    averaged_data = data.groupby("t")[["Mx", "My", "Mz"]].mean().reset_index()

    # Sample every 10th value from "My" and the corresponding "t" values
    sampled_data = averaged_data.iloc[100::10]

    # Store the sampled data for plotting
    data_list.append(sampled_data)

# Plot the "My" vs "t" for each case
plt.figure(figsize=(12, 8))

for i, sampled_data in enumerate(data_list):
    plt.plot(sampled_data["t"], sampled_data["My"], marker='o', linestyle='-', label=folders[i])

# Label the plot
plt.xlabel("Time (t)")
plt.ylabel("My")
plt.title("Comparison of My vs Time Across 4 Cases")
plt.grid()
plt.legend()
plt.show()

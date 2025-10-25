from mpl_toolkits.mplot3d import Axes3D
import numpy as np
import yaml
import os
import matplotlib.pyplot as plt

# Read all point data from YAML file
def read_yaml_points(file_path):
    with open(file_path, 'r') as file:
        data = yaml.safe_load(file)
    return data

# Extract points for each area
def extract_points(data):
    areas = {}
    for area_name, points_list in data.items():
        if area_name != '%YAML:1.0':  # Skip YAML version info
            points = []
            for point_dict in points_list:
                # Handle different coordinate representations
                if isinstance(point_dict, dict):
                    x = point_dict.get('x', 0)
                    y = point_dict.get('y', 0)
                    z = point_dict.get('z', 0)
                    points.append([x, y, z])
            areas[area_name] = np.array(points)
    return areas

# Assign different colors to each area
def get_colors_for_areas(area_names):
    # Define distinct colors for different areas
    colors = {
        'Middle_Line': 'red',
        'Left_Road': 'green',
        'Right_Road': 'blue',
        'Enemy_Buff': 'purple',
        'Self_Fortress': 'orange',
        'Enemy_Fortress': 'cyan'
    }
    # Use default colors for any areas not explicitly defined
    default_colors = plt.cm.tab10.colors
    result = {}
    for i, name in enumerate(area_names):
        if name in colors:
            result[name] = colors[name]
        else:
            result[name] = default_colors[i % len(default_colors)]
    return result

# Visualize all areas in separate subplots
def visualize_all_areas_separate(areas, colors):
    # Calculate the number of rows and columns for subplots
    num_areas = len(areas)
    num_cols = 2  # Adjust number of columns as needed
    num_rows = (num_areas + num_cols - 1) // num_cols  # Ceiling division
    
    # Create a figure with subplots
    fig = plt.figure(figsize=(5 * num_cols, 5 * num_rows))
    
    # Plot each area in a separate subplot
    for i, (area_name, points) in enumerate(areas.items(), 1):
        # Create a subplot for this area
        ax = fig.add_subplot(num_rows, num_cols, i, projection='3d')
        
        if len(points) > 0:
            color = colors[area_name]
            
            # Plot points
            x = points[:, 0]
            y = points[:, 1]
            z = points[:, 2]
            ax.scatter(x, y, z, c=color, marker='o', s=50)
            
            # Connect points to form a polygon (closed shape)
            if len(points) > 1:
                # Connect the last point back to the first to form a closed shape
                closed_points = np.vstack((points, points[0]))
                ax.plot(closed_points[:, 0], closed_points[:, 1], closed_points[:, 2], 
                       color=color, linewidth=2)
            
            # Add label for the area
            center_x = np.mean(x)
            center_y = np.mean(y)
            center_z = np.max(z) + 0.2  # Slightly above the highest point of the area
            ax.text(center_x, center_y, center_z, area_name, fontsize=10, 
                   ha='center', bbox=dict(boxstyle="round,pad=0.3", facecolor=color, alpha=0.5))
        
        # Set axis labels and title
        ax.set_xlabel('X-axis')
        ax.set_ylabel('Y-axis')
        ax.set_zlabel('Z-axis')
        ax.set_title(f'{area_name} Visualization')
        
        # Adjust viewing angle for better perspective
        ax.view_init(elev=30, azim=45)
    
    # Adjust layout and display
    plt.tight_layout()
    plt.show()

# Main function
def main():
    file_path = '/home/wyh/Project/track_test/config/RM2025_Points.yaml'
    
    # Check if file exists
    if not os.path.exists(file_path):
        print(f"Error: File {file_path} does not exist")
        return
    
    # Read data from YAML file
    data = read_yaml_points(file_path)
    
    # Extract points for each area
    areas = extract_points(data)
    
    # Assign colors to each area
    colors = get_colors_for_areas(areas.keys())
    
    # Visualize all areas in separate subplots
    visualize_all_areas_separate(areas, colors)

if __name__ == "__main__":
    main()
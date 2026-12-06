# This program cleans YOLO v11 label files by removing small polygons
# for specified classes and optionally simplifies polygons to reduce vertices.
# It processes all .txt files in a given directory and rewrites them with cleaned data.
import os
import numpy as np
from pathlib import Path

labels_dir_to_clean = Path('/home/dxcheng/mtc-distress-id/util/processed_frames/Results12-28-2025/labels')

def point_to_line_distance(point, line_start, line_end):
    """
    Calculate the perpendicular distance from a point to a line segment.
    
    Args:
        point: [x, y] coordinates of the point
        line_start: [x, y] coordinates of line segment start
        line_end: [x, y] coordinates of line segment end
        
    Returns:
        Perpendicular distance from point to line segment
    """
    point = np.array(point)
    line_start = np.array(line_start)
    line_end = np.array(line_end)
    
    # Vector from line_start to line_end
    line_vec = line_end - line_start
    # Vector from line_start to point
    point_vec = point - line_start
    
    # Length of line segment squared
    line_len_sq = np.dot(line_vec, line_vec)
    
    if line_len_sq == 0:
        # Line segment is a point
        return np.linalg.norm(point - line_start)
    
    # Projection parameter
    t = np.clip(np.dot(point_vec, line_vec) / line_len_sq, 0.0, 1.0)
    
    # Closest point on line segment
    closest_point = line_start + t * line_vec
    
    # Distance from point to closest point on line
    return np.linalg.norm(point - closest_point)

def douglas_peucker_simplify(points, epsilon):
    """
    Simplify a polygon using the Douglas-Peucker algorithm.
    
    Args:
        points: Array of shape (n, 2) with polygon vertices
        epsilon: Maximum distance tolerance for simplification
        
    Returns:
        Simplified array of points
    """
    if len(points) <= 2:
        return points
    
    # Find the point with maximum distance from the line between first and last points
    max_dist = 0
    max_idx = 0
    first_point = points[0]
    last_point = points[-1]
    
    for i in range(1, len(points) - 1):
        dist = point_to_line_distance(points[i], first_point, last_point)
        if dist > max_dist:
            max_dist = dist
            max_idx = i
    
    # If max distance is greater than epsilon, recursively simplify
    if max_dist > epsilon:
        # Recursively simplify both parts
        left_part = douglas_peucker_simplify(points[:max_idx + 1], epsilon)
        right_part = douglas_peucker_simplify(points[max_idx:], epsilon)
        
        # Combine results (avoid duplicate point at max_idx)
        return np.vstack([left_part[:-1], right_part])
    else:
        # All points are within epsilon, return only endpoints
        return np.array([first_point, last_point])

def simplify_polygon(coords, epsilon=0.0005, min_vertices=4):
    """
    Simplify a polygon by reducing vertices while preserving shape.
    
    Args:
        coords: List of [x1, y1, x2, y2, ..., xn, yn] coordinates
        epsilon: Simplification tolerance (default: 0.0005, normalized coordinates)
        min_vertices: Minimum number of vertices to keep (default: 4)
        
    Returns:
        Simplified list of coordinates [x1, y1, x2, y2, ...]
    """
    if len(coords) < 6:  # Need at least 3 points
        return coords
    
    # Reshape coordinates into pairs
    points = np.array(coords).reshape(-1, 2)
    
    # Ensure polygon is closed (first and last points should be the same for Douglas-Peucker)
    # But for YOLO format, we don't need to close it
    # Apply Douglas-Peucker
    simplified_points = douglas_peucker_simplify(points, epsilon)
    
    # Ensure minimum vertices
    if len(simplified_points) < min_vertices:
        # If simplified too much, keep original but try with smaller epsilon
        if len(points) > min_vertices:
            # Keep first, middle points, and last
            indices = np.linspace(0, len(points) - 1, min_vertices, dtype=int)
            simplified_points = points[indices]
        else:
            simplified_points = points
    
    # Flatten back to [x1, y1, x2, y2, ...] format
    return simplified_points.flatten().tolist()

def calculate_polygon_area(coords):
    """
    Calculate the area of a polygon using the shoelace formula.
    Coordinates are normalized (0-1 range), so area is also normalized.
    
    Args:
        coords: List of [x1, y1, x2, y2, ..., xn, yn] coordinates
        
    Returns:
        Area of the polygon (normalized, 0-1 range)
    """
    if len(coords) < 6:  # Need at least 3 points (6 values)
        return 0.0
    
    # Reshape coordinates into pairs
    points = np.array(coords).reshape(-1, 2)
    n = len(points)
    
    # Shoelace formula
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += points[i][0] * points[j][1]
        area -= points[j][0] * points[i][1]
    
    return abs(area) / 2.0

def clean_label_file(file_path, classes_to_filter, min_area=0.005,
                     simplify=True, simplify_epsilon=0.0005, min_vertices=4,
                     simplify_class_ids=None, max_area_change_ratio=0.05):
    """
    Clean a YOLO v11 label file by removing small polygons for specific classes
    and optionally simplifying polygons to reduce vertices.
    
    Args:
        file_path: Path to the label file
        classes_to_filter: Set of class IDs to filter
        min_area: Minimum area threshold (default: 0.005)
        simplify: Whether to simplify polygons (default: True)
        simplify_epsilon: Simplification tolerance (default: 0.0005)
        min_vertices: Minimum number of vertices to keep (default: 4)
        simplify_class_ids: Optional set of class IDs to simplify. If None,
            simplify all classes.
        max_area_change_ratio: Maximum allowed relative area change after
            simplification. Larger values permit more aggressive simplification.
        
    Returns:
        Tuple of (number of lines removed, number of lines kept, 
                 total vertices before, total vertices after, 
                 total area before, total area after)
    """
    with open(file_path, 'r') as f:
        lines = f.readlines()
    
    cleaned_lines = []
    removed_count = 0
    total_vertices_before = 0
    total_vertices_after = 0
    total_area_before = 0.0
    total_area_after = 0.0
    
    for line in lines:
        line = line.strip()
        if not line:  # Skip empty lines
            cleaned_lines.append(line)
            continue
        
        # Parse the line: class_id x1 y1 x2 y2 ...
        parts = line.split()
        if len(parts) < 3:  # Need at least class_id and one coordinate pair
            cleaned_lines.append(line)
            continue
        
        class_id = int(parts[0])
        coords = [float(x) for x in parts[1:]]
        
        # Track original polygon stats
        original_vertices = len(coords) // 2
        original_area = calculate_polygon_area(coords)
        total_vertices_before += original_vertices
        total_area_before += original_area
        
        # Check if this class should be filtered
        if class_id in classes_to_filter:
            if original_area < min_area:
                removed_count += 1
                continue  # Skip this line
        
        # Simplify polygon if requested (optionally restricted to selected classes)
        should_simplify_this_class = (
            simplify_class_ids is None or class_id in simplify_class_ids
        )
        if simplify and should_simplify_this_class and original_vertices > min_vertices:
            simplified_coords = simplify_polygon(coords, simplify_epsilon, min_vertices)
            simplified_vertices = len(simplified_coords) // 2
            simplified_area = calculate_polygon_area(simplified_coords)
            
            # Only use simplified version if area is preserved within configured tolerance
            if simplified_area > 0 and abs(simplified_area - original_area) / original_area < max_area_change_ratio:
                coords = simplified_coords
                total_vertices_after += simplified_vertices
                total_area_after += simplified_area
            else:
                # Keep original if simplification changes area too much
                total_vertices_after += original_vertices
                total_area_after += original_area
        else:
            total_vertices_after += original_vertices
            total_area_after += original_area
        
        # Reconstruct the line with class_id and coordinates
        coord_str = ' '.join([f'{c:.6f}' for c in coords])
        cleaned_lines.append(f'{class_id} {coord_str}')
    
    # Sort lines by class ID in descending order (larger class numbers first)
    # Separate empty lines and non-empty lines for sorting
    non_empty_lines = [line for line in cleaned_lines if line.strip()]
    empty_lines = [line for line in cleaned_lines if not line.strip()]
    
    # Sort non-empty lines by class ID (first number) in descending order
    def get_class_id(line):
        parts = line.split()
        if parts:
            try:
                return int(parts[0])
            except ValueError:
                return -1  # Put invalid lines at the end
        return -1
    
    non_empty_lines.sort(key=get_class_id, reverse=True)
    
    # Combine sorted non-empty lines with empty lines (empty lines at the end)
    sorted_lines = non_empty_lines + empty_lines
    
    # Write cleaned content back to file
    with open(file_path, 'w') as f:
        f.write('\n'.join(sorted_lines))
        if sorted_lines:  # Add newline at end if file is not empty
            f.write('\n')
    
    return (removed_count, len(sorted_lines), 
            total_vertices_before, total_vertices_after,
            total_area_before, total_area_after)

def simplify_labels(
    labels_dir,
    simplify_class_ids=None,
    simplify_epsilon=0.0005,
    min_vertices=3,
    max_area_change_ratio=0.05,
):
    """
    Simplify and clean label files in a directory.
    
    Args:
        labels_dir: Path object or string path to the labels directory
        simplify_class_ids: Optional set of class IDs to simplify. If None,
            simplify all classes.
        simplify_epsilon: Douglas-Peucker tolerance (normalized coordinates).
            Larger values simplify more aggressively.
        min_vertices: Minimum vertices to retain per polygon.
        max_area_change_ratio: Maximum allowed relative area change after
            simplification.
    """
    # Convert to Path if it's a string
    if isinstance(labels_dir, str):
        labels_dir = Path(labels_dir)
    
    classes_to_filter = {3, 4, 5, 9, 10, 11, 12, 13, 14, 15, 16}
    min_area = 0.005
    
    # Simplification settings
    simplify_polygons = True

    # Process all .txt files in the labels directory
    txt_files = list(labels_dir.glob('*.txt'))
    print(f"Found {len(txt_files)} label files to process")
    if simplify_polygons:
        print(f"Polygon simplification: Enabled (epsilon={simplify_epsilon}, min_vertices={min_vertices})")
    else:
        print(f"Polygon simplification: Disabled")

    total_removed = 0
    total_kept = 0
    total_vertices_before = 0
    total_vertices_after = 0
    total_area_before = 0.0
    total_area_after = 0.0
    files_processed = 0

    for txt_file in txt_files:
        try:
            removed, kept, vert_before, vert_after, area_before, area_after = clean_label_file(
                txt_file, classes_to_filter, min_area, 
                simplify=simplify_polygons, 
                simplify_epsilon=simplify_epsilon,
                min_vertices=min_vertices,
                simplify_class_ids=simplify_class_ids,
                max_area_change_ratio=max_area_change_ratio,
            )
            total_removed += removed
            total_kept += kept
            total_vertices_before += vert_before
            total_vertices_after += vert_after
            total_area_before += area_before
            total_area_after += area_after
            files_processed += 1
            
            if removed > 0 or (simplify_polygons and vert_before > vert_after):
                msg = f"  {txt_file.name}: Removed {removed} line(s), Kept {kept} line(s)"
                if simplify_polygons and vert_before > vert_after:
                    reduction = ((vert_before - vert_after) / vert_before * 100) if vert_before > 0 else 0
                    msg += f", Vertices: {vert_before} → {vert_after} ({reduction:.1f}% reduction)"
                print(msg)
        except Exception as e:
            print(f"Error processing {txt_file.name}: {e}")

    print(f"\nSummary:")
    print(f"  Files processed: {files_processed}")
    print(f"  Total lines removed: {total_removed}")
    print(f"  Total lines kept: {total_kept}")
    print(f"  Classes filtered: {sorted(classes_to_filter)}")
    print(f"  Minimum area threshold: {min_area}")
    
    if simplify_polygons:
        vertex_reduction = ((total_vertices_before - total_vertices_after) / total_vertices_before * 100) if total_vertices_before > 0 else 0
        area_change = ((total_area_after - total_area_before) / total_area_before * 100) if total_area_before > 0 else 0
        print(f"\nSimplification Statistics:")
        print(f"  Total vertices: {total_vertices_before} → {total_vertices_after} ({vertex_reduction:.1f}% reduction)")
        print(f"  Total area: {total_area_before:.6f} → {total_area_after:.6f} ({area_change:+.2f}% change)")
        # print(f"  Simplification epsilon: {simplify_epsilon}")
        print(f"  Minimum vertices: {min_vertices}")    

if __name__ == "__main__":
    # Configuration
    labels_dir = labels_dir_to_clean #Path('/home/dxcheng/mtc-distress-id/data/2025spring/2025-3-29ChicoGroup2/GX011418.MP4/processed_frames/Results12-28-2025/labels')
    simplify_labels(labels_dir)
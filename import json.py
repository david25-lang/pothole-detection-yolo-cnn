import json
import os
import shutil
from pathlib import Path

def convert_coco_to_yolo(coco_json_path, images_dir, output_dir, split_name):
    """
    Convert COCO format annotations to YOLO format
    
    Args:
        coco_json_path: Path to COCO JSON annotation file
        images_dir: Directory containing the images
        output_dir: Output directory for YOLO format dataset
        split_name: 'train' or 'val'
    """
    # Load COCO JSON
    with open(coco_json_path, 'r') as f:
        coco_data = json.load(f)
    
    # Create output directories
    images_out = Path(output_dir) / split_name / 'images'
    labels_out = Path(output_dir) / split_name / 'labels'
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)
    
    # Create image_id to filename mapping
    image_info = {img['id']: img for img in coco_data['images']}
    
    # Group annotations by image_id
    annotations_by_image = {}
    for ann in coco_data['annotations']:
        image_id = ann['image_id']
        if image_id not in annotations_by_image:
            annotations_by_image[image_id] = []
        annotations_by_image[image_id].append(ann)
    
    # Process each image
    processed = 0
    skipped = 0
    
    for img_id, img_data in image_info.items():
        filename = img_data['file_name']
        img_width = img_data['width']
        img_height = img_data['height']
        
        # Source image path
        src_img = Path(images_dir) / filename
        
        if not src_img.exists():
            print(f"Warning: Image not found: {src_img}")
            skipped += 1
            continue
        
        # Copy image to output directory
        dst_img = images_out / filename
        shutil.copy2(src_img, dst_img)
        
        # Create YOLO format label file
        label_filename = Path(filename).stem + '.txt'
        label_path = labels_out / label_filename
        
        # Convert annotations to YOLO format
        yolo_annotations = []
        if img_id in annotations_by_image:
            for ann in annotations_by_image[img_id]:
                # COCO bbox format: [x, y, width, height] (top-left corner)
                bbox = ann['bbox']
                x, y, w, h = bbox
                
                # Convert to YOLO format: [class_id, x_center, y_center, width, height] (normalized)
                x_center = (x + w / 2) / img_width
                y_center = (y + h / 2) / img_height
                norm_width = w / img_width
                norm_height = h / img_height
                
                # YOLO class_id is category_id - 1 (0-indexed)
                class_id = ann['category_id'] - 1
                
                yolo_annotations.append(f"{class_id} {x_center:.6f} {y_center:.6f} {norm_width:.6f} {norm_height:.6f}")
        
        # Write YOLO label file
        with open(label_path, 'w') as f:
            f.write('\n'.join(yolo_annotations))
        
        processed += 1
        if processed % 100 == 0:
            print(f"Processed {processed} images for {split_name}...")
    
    print(f"\n{split_name.upper()} - Processed: {processed}, Skipped: {skipped}")
    return processed, skipped


def create_yaml_config(output_dir, class_names):
    """Create YOLO data.yaml configuration file"""
    yaml_content = f"""# Dataset configuration for YOLO
path: {output_dir}  # dataset root dir
train: train/images  # train images (relative to 'path')
val: val/images  # val images (relative to 'path')

# Classes
names:
"""
    for i, name in enumerate(class_names):
        yaml_content += f"  {i}: {name}\n"
    
    yaml_path = Path(output_dir) / 'data.yaml'
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
    
    print(f"\nCreated configuration file: {yaml_path}")


def main():
    # Define paths - UPDATE THESE TO YOUR ACTUAL PATHS
    base_dir = r"c:\Users\PC\Desktop\yolo\raw_dataset"
    
    train_json = os.path.join(base_dir, "train_annotations1.json")
    train_images = os.path.join(base_dir, "dataset", "dataset", "train", "images")
    
    valid_json = os.path.join(base_dir, "valid_annotations1.json")
    valid_images = os.path.join(base_dir, "dataset", "dataset", "valid", "images")
    
    # Output directory for YOLO format dataset
    output_dir = r"c:\Users\PC\Desktop\yolo\pothole_dataset_yolo"
    
    print("=" * 60)
    print("CONVERTING DATASET TO YOLO FORMAT")
    print("=" * 60)
    
    # Convert training set
    print("\n[1/3] Converting training set...")
    train_processed, train_skipped = convert_coco_to_yolo(
        train_json, train_images, output_dir, 'train'
    )
    
    # Convert validation set
    print("\n[2/3] Converting validation set...")
    val_processed, val_skipped = convert_coco_to_yolo(
        valid_json, valid_images, output_dir, 'val'
    )
    
    # Create YAML config
    print("\n[3/3] Creating YAML configuration...")
    class_names = ['pothole', 'cracks', 'open_manhole']
    create_yaml_config(output_dir, class_names)
    
    print("\n" + "=" * 60)
    print("CONVERSION COMPLETE!")
    print("=" * 60)
    print(f"\nDataset Statistics:")
    print(f"  Training images:   {train_processed}")
    print(f"  Validation images: {val_processed}")
    print(f"  Total images:      {train_processed + val_processed}")
    print(f"\nClasses: {', '.join(class_names)}")
    print(f"\nYOLO dataset location: {output_dir}")
    print(f"\nTo train YOLO, use:")
    print(f"  yolo task=detect mode=train model=yolov8n.pt data={os.path.join(output_dir, 'data.yaml')} epochs=100 imgsz=640")


if __name__ == "__main__":
    main()
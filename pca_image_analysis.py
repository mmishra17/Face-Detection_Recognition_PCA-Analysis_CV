import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def load_and_preprocess_images(folder_path, target_size=(64, 64), grayscale=True):
    """
    Load and preprocess all images from a folder.
    
    Args:
        folder_path: Path to folder containing images
        target_size: Target size for resizing (width, height)
        grayscale: Whether to convert to grayscale
    
    Returns:
        images: List of preprocessed images
        image_names: List of image filenames
        image_matrix: Matrix where each row is a flattened image
    """
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    image_files = [f for f in Path(folder_path).iterdir() 
                   if f.suffix.lower() in image_extensions]
    
    if not image_files:
        raise ValueError(f"No image files found in {folder_path}")
    
    images = []
    image_names = []
    image_vectors = []
    
    print(f"Loading {len(image_files)} images...")
    
    for img_file in image_files:
        img = cv2.imread(str(img_file))
        if img is None:
            print(f"Warning: Could not load {img_file.name}")
            continue
        
        # Convert to grayscale if needed
        if grayscale:
            if len(img.shape) == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Resize to target size
        img_resized = cv2.resize(img, target_size)
        
        # Store original image
        images.append(img_resized)
        image_names.append(img_file.stem)
        
        # Flatten image to vector
        img_vector = img_resized.flatten()
        image_vectors.append(img_vector)
    
    # Convert to numpy array
    image_matrix = np.array(image_vectors, dtype=np.float32)
    
    print(f"Successfully loaded {len(images)} images")
    print(f"Image matrix shape: {image_matrix.shape} (num_images x num_pixels)")
    
    return images, image_names, image_matrix


def apply_pca(image_matrix, n_components=None, variance_threshold=0.95):
    """
    Apply PCA on image matrix.
    
    Args:
        image_matrix: Matrix where each row is a flattened image
        n_components: Number of components to keep (None for variance_threshold)
        variance_threshold: Cumulative variance to retain (used if n_components is None)
    
    Returns:
        pca: Fitted PCA object
        transformed_data: Transformed data in PCA space
        scaler: StandardScaler used for preprocessing
    """
    print("\nApplying PCA...")
    
    # Standardize the data (zero mean, unit variance)
    scaler = StandardScaler()
    image_matrix_scaled = scaler.fit_transform(image_matrix)
    
    # Determine number of components if not specified
    if n_components is None:
        # First fit with all components to find variance ratio
        temp_pca = PCA()
        temp_pca.fit(image_matrix_scaled)
        cumulative_variance = np.cumsum(temp_pca.explained_variance_ratio_)
        n_components = np.where(cumulative_variance >= variance_threshold)[0][0] + 1
        print(f"Number of components needed for {variance_threshold*100:.1f}% variance: {n_components}")
    
    # Apply PCA
    pca = PCA(n_components=n_components)
    transformed_data = pca.fit_transform(image_matrix_scaled)
    
    print(f"Original dimension: {image_matrix.shape[1]}")
    print(f"Reduced dimension: {transformed_data.shape[1]}")
    print(f"Compression ratio: {transformed_data.shape[1]/image_matrix.shape[1]*100:.2f}%")
    print(f"Explained variance: {pca.explained_variance_ratio_.sum()*100:.2f}%")
    
    return pca, transformed_data, scaler


def visualize_principal_components(pca, target_size, n_components_to_show=16, save_path=None):
    """
    Visualize the principal components as images.
    
    Args:
        pca: Fitted PCA object
        target_size: Original image size (height, width)
        n_components_to_show: Number of components to visualize
        save_path: Path to save the visualization
    """
    n_components = min(n_components_to_show, pca.n_components_)
    n_cols = 4
    n_rows = (n_components + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 3*n_rows))
    axes = axes.flatten() if n_components > 1 else [axes]
    
    for i in range(n_components):
        # Get principal component
        pc = pca.components_[i]
        
        # Reshape to image
        pc_image = pc.reshape(target_size)
        
        # Normalize for visualization
        pc_image = (pc_image - pc_image.min()) / (pc_image.max() - pc_image.min() + 1e-8)
        
        axes[i].imshow(pc_image, cmap='gray')
        variance = pca.explained_variance_ratio_[i] * 100
        axes[i].set_title(f'PC {i+1}\n({variance:.2f}% var)')
        axes[i].axis('off')
    
    # Hide unused subplots
    for i in range(n_components, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Principal components visualization saved to: {save_path}")
    
    return fig


def reconstruct_images(pca, transformed_data, scaler, target_size, original_images, image_names, 
                       n_components_list=[5, 10, 20, 50], save_path=None):
    """
    Reconstruct images using different numbers of principal components.
    
    Args:
        pca: Fitted PCA object
        transformed_data: Transformed data in PCA space
        scaler: StandardScaler used for preprocessing
        target_size: Original image size (height, width)
        original_images: List of original images
        image_names: List of image names
        n_components_list: List of component counts to test
        save_path: Path to save the reconstruction visualization
    """
    n_samples = min(3, len(original_images))  # Show first 3 images
    
    fig, axes = plt.subplots(n_samples, len(n_components_list) + 1, figsize=(15, 4*n_samples))
    
    if n_samples == 1:
        axes = axes.reshape(1, -1)
    
    for img_idx in range(n_samples):
        # Original image
        axes[img_idx, 0].imshow(original_images[img_idx], cmap='gray')
        axes[img_idx, 0].set_title('Original', fontweight='bold')
        axes[img_idx, 0].axis('off')
        
        # Reconstructions with different component counts
        for comp_idx, n_comp in enumerate(n_components_list):
            if n_comp > pca.n_components_:
                axes[img_idx, comp_idx + 1].text(0.5, 0.5, f'N/A\n(n_comp={pca.n_components_})', 
                                                  ha='center', va='center')
                axes[img_idx, comp_idx + 1].axis('off')
                continue
            
            # Get reduced representation
            reduced_data = transformed_data[img_idx, :n_comp].reshape(1, -1)
            
            # Reconstruct using only n_comp components
            # Project back to original space using only selected components
            pca_partial = PCA(n_components=n_comp)
            pca_partial.components_ = pca.components_[:n_comp]
            pca_partial.mean_ = pca.mean_
            pca_partial.n_components_ = n_comp
            
            # Reconstruct
            reconstructed = pca_partial.inverse_transform(reduced_data)
            
            # Denormalize
            reconstructed = scaler.inverse_transform(reconstructed)
            
            # Reshape and normalize for display
            recon_image = reconstructed[0].reshape(target_size)
            recon_image = np.clip(recon_image, 0, 255)
            
            axes[img_idx, comp_idx + 1].imshow(recon_image, cmap='gray')
            axes[img_idx, comp_idx + 1].set_title(f'{n_comp} components')
            axes[img_idx, comp_idx + 1].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Reconstruction visualization saved to: {save_path}")
    
    return fig


def plot_variance_explained(pca, save_path=None):
    """
    Plot explained variance ratio for principal components.
    
    Args:
        pca: Fitted PCA object
        save_path: Path to save the plot
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Individual explained variance
    n_show = min(50, pca.n_components_)
    ax1.bar(range(1, n_show + 1), pca.explained_variance_ratio_[:n_show])
    ax1.set_xlabel('Principal Component')
    ax1.set_ylabel('Explained Variance Ratio')
    ax1.set_title(f'Explained Variance per Component (first {n_show})')
    ax1.grid(True, alpha=0.3)
    
    # Cumulative explained variance
    cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
    ax2.plot(range(1, pca.n_components_ + 1), cumulative_variance, 'b-', linewidth=2)
    ax2.axhline(y=0.95, color='r', linestyle='--', label='95% threshold')
    ax2.set_xlabel('Number of Components')
    ax2.set_ylabel('Cumulative Explained Variance')
    ax2.set_title('Cumulative Explained Variance')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Variance plot saved to: {save_path}")
    
    return fig


def plot_pca_space_2d(transformed_data, image_names, save_path=None):
    """
    Plot the first 2 principal components as a scatter plot.
    
    Args:
        transformed_data: Transformed data in PCA space
        image_names: List of image names
        save_path: Path to save the plot
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    ax.scatter(transformed_data[:, 0], transformed_data[:, 1], s=100, alpha=0.6)
    
    # Add labels
    for i, name in enumerate(image_names):
        ax.annotate(name[:10], (transformed_data[i, 0], transformed_data[i, 1]), 
                   fontsize=8, alpha=0.7)
    
    ax.set_xlabel(f'First Principal Component (PC1)')
    ax.set_ylabel(f'Second Principal Component (PC2)')
    ax.set_title('2D Visualization of Images in PCA Space')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"2D PCA space plot saved to: {save_path}")
    
    return fig


def process_pca_folder(input_folder, output_folder, target_size=(64, 64), 
                       n_components=None, variance_threshold=0.95):
    """
    Process all images in input folder, apply PCA, and save results to output folder.
    
    Args:
        input_folder: Path to folder containing input images
        output_folder: Path to folder where results will be saved
        target_size: Target size for resizing images
        n_components: Number of components to keep (None for variance_threshold)
        variance_threshold: Cumulative variance to retain
    """
    # Create output folder
    os.makedirs(output_folder, exist_ok=True)
    
    print("=" * 60)
    print("PCA IMAGE ANALYSIS")
    print("=" * 60)
    
    # Load images
    images, image_names, image_matrix = load_and_preprocess_images(
        input_folder, target_size=target_size, grayscale=True
    )
    
    # Apply PCA
    pca, transformed_data, scaler = apply_pca(
        image_matrix, n_components=n_components, variance_threshold=variance_threshold
    )
    
    # Save results
    print("\nGenerating visualizations...")
    
    # 1. Principal components visualization
    pc_path = os.path.join(output_folder, "principal_components.png")
    visualize_principal_components(pca, target_size, n_components_to_show=16, save_path=pc_path)
    plt.close()
    
    # 2. Variance explained plot
    variance_path = os.path.join(output_folder, "variance_explained.png")
    plot_variance_explained(pca, save_path=variance_path)
    plt.close()
    
    # 3. 2D PCA space visualization
    if transformed_data.shape[1] >= 2:
        space_2d_path = os.path.join(output_folder, "pca_space_2d.png")
        plot_pca_space_2d(transformed_data, image_names, save_path=space_2d_path)
        plt.close()
    
    # 4. Image reconstruction comparison
    recon_path = os.path.join(output_folder, "reconstruction_comparison.png")
    reconstruct_images(pca, transformed_data, scaler, target_size, images, image_names,
                       n_components_list=[5, 10, 20, min(50, pca.n_components_)], 
                       save_path=recon_path)
    plt.close()
    
    # 5. Save PCA statistics
    stats_path = os.path.join(output_folder, "pca_statistics.txt")
    with open(stats_path, 'w') as f:
        f.write("PCA ANALYSIS STATISTICS\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Number of images: {len(images)}\n")
        f.write(f"Original image size: {target_size}\n")
        f.write(f"Original dimension: {image_matrix.shape[1]} pixels\n")
        f.write(f"Number of components: {pca.n_components_}\n")
        f.write(f"Reduced dimension: {transformed_data.shape[1]}\n")
        f.write(f"Compression ratio: {transformed_data.shape[1]/image_matrix.shape[1]*100:.2f}%\n")
        f.write(f"Total explained variance: {pca.explained_variance_ratio_.sum()*100:.2f}%\n\n")
        
        f.write("Explained Variance per Component:\n")
        f.write("-" * 60 + "\n")
        for i in range(min(20, pca.n_components_)):
            f.write(f"PC {i+1}: {pca.explained_variance_ratio_[i]*100:.4f}%\n")
    
    print(f"\nPCA statistics saved to: {stats_path}")
    
    # 6. Save transformed data (compressed representation)
    np.save(os.path.join(output_folder, "transformed_data.npy"), transformed_data)
    print(f"Transformed data saved to: {os.path.join(output_folder, 'transformed_data.npy')}")
    
    print("\n" + "=" * 60)
    print("PCA ANALYSIS COMPLETE!")
    print(f"Results saved to: {output_folder}")
    print("=" * 60)


if __name__ == "__main__":
    # Default folders
    input_folder = "input_images"
    output_folder = "pca_results"
    
    # Process all images
    if os.path.exists(input_folder):
        process_pca_folder(
            input_folder=input_folder,
            output_folder=output_folder,
            target_size=(64, 64),  # Resize to 64x64 for faster processing
            n_components=None,  # Auto-determine based on variance_threshold
            variance_threshold=0.95  # Keep 95% of variance
        )
    else:
        print(f"Input folder '{input_folder}' not found.")
        print("Please create an input_images folder and add some images to process.")


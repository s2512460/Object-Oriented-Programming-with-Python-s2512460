from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import ImageGrid
import tensorflow as tf

def visualize_latent(z_np, labels, dset_name):
    tsne = TSNE(n_components=2, random_state=42)
    z_2d = tsne.fit_transform(z_np)
    filename = f'./latent_space_{dset_name}.pdf'
    plt.figure(figsize=(8, 6))
    plt.scatter(z_2d[:, 0], z_2d[:, 1], s=5,c=labels,cmap='tab10', alpha=0.6)
    plt.title("t-SNE visualization of VAE latent space")
    plt.xlabel("t-SNE dim 1")
    plt.ylabel("t-SNE dim 2")
    plt.savefig(filename, dpi=300)
    print(f'Saved figure as latent_space_{dset_name}.pdf')
    

def plot_grid(images,name,N=10,C=10,figsize=(24., 28.)):
    fig = plt.figure(figsize=figsize)
    grid = ImageGrid(fig, 111,  # similar to subplot(111)
                     nrows_ncols=(N, C),  
                     axes_pad=0,  # pad between Axes in inch.
                     )
    
    for ax, im in zip(grid, images):
        # Iterating over the grid returns the Axes.
        im = tf.clip_by_value(im,0,1)
        ax.imshow(im)
        ax.set_xticks([])
        ax.set_yticks([])
    
    plt.subplots_adjust(wspace=0, hspace=0)
    plt.savefig('./'+name+'.pdf')
    plt.close()
    print(f'Saved figure as {name}.pdf')
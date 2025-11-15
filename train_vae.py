import argparse
from data_loader import DataLoader
import textwrap
import tensorflow as tf
from vaes import VAE
from plot import visualize_latent, plot_grid




parser = argparse.ArgumentParser(prog='Train VAE',
                                    formatter_class=argparse.RawDescriptionHelpFormatter,
                                    description=textwrap.dedent('''\
                                                                        train VAE 
                                                            ---------------------------------------------
                                                            train VAE model using b&w number images and color number images and visualize the result.
                                                            
                                                            Methods:
                                                            1) train: trains the VAE using selected dataset
                                                            2) visualize_latent: visualize latent space z 
                                                            3) generate_from_prior: generate new images sampling z from the prior p(z)
                                                            4) generate_from_posterior: generate new images but this time sampling z from the posterior distribution q(z|x)
                                                             '''),
                                    epilog=textwrap.dedent('''\
                                                                         useage
                                                            --------------------------------------------- 
                                                            # Example 1 — Train BW dataset for 20 epochs and visualize latent space
                                                            python train_vae.py --dset mnist_bw_te --epochs 20 --visualize_latent
                                                            # Example 2 — Train color test dataset, visualize latent space z and generate images
                                                            python train_vae.py --dset mnist_color_te --epochs 10 --visualize_latent --generate_from_prior --generate_from_posterior
                                                            ''')) 

parser.add_argument('--dset', help = 'choose one dataset',type = str, choices=['mnist_bw','mnist_bw_te','mnist_color','mnist_color_te'], required=True)
parser.add_argument('--epochs', help = 'choose number of train epochs',type = int, default=20)
parser.add_argument('--visualize_latent', action='store_true', help='visualize latent space using t-SNE')
parser.add_argument('--generate_from_prior', action='store_true', help='generate images from prior distribution')
parser.add_argument('--generate_from_posterior', action='store_true', help='generate images from posterior distribution')


class TrainVAE:
    """
    a train class that encapsulates methods for training a VAE model,
    and visualize latent space z and generate images
    """

    def __init__(self,args):
        """
        initialize the VAE model type, DataLoader and Labels for visualize latent space z
        @param args the args get from command line
        """
        self.args = args
        self.parser = parser
        self._model_type = 'mlp' if self.args.dset in ['mnist_bw', 'mnist_bw_te'] else 'conv'
        self._model = VAE(type=self._model_type)

        self._optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)

        self._data_loader = None
        self._dataset_batched = None
        self._dataset = None
        self._labels = None

    @property
    def help(self):
        """
        print the command-line help message
        """
        self.parser.print_help()
    
    def get_data(self):
        self._data_loader = DataLoader(self.args.dset)
        self._dataset_batched = self._data_loader()
        self._dataset = self._data_loader.data_array
        self._labels = self._data_loader.get_labels() if self.args.dset in['mnist_bw_te', 'mnist_color_te'] else None

    def train(self):
        """
        train the VAE model for the number of epochs specified in args
        accumulate the average loss and print it 
        """
        print('starting training')
        for e in range(self.args.epochs):
            epoch_loss = 0
            batch_count = 0
        
            for tr_batch in self._dataset_batched:
                loss = self._model.train(tr_batch, self._optimizer)
                epoch_loss += loss.numpy()
                batch_count += 1
        
            avg_loss = epoch_loss / batch_count
            print(f"Epoch {e+1}/{self.args.epochs}, Loss: {avg_loss:.4f}")
    
    def visualize_latent(self):
        """
        visualize the latent space
        if dataset does not have labels, raise ValueError
        """
        if self.args.visualize_latent:
            if self._labels is None:
                raise ValueError (f'Labels are not found for {self.args.dset}. Can not visualize latent space.')
            z, _, _ = self._model.encoder(self._dataset)
            z_np = z.numpy()
            print('generate latent spase z')
            visualize_latent(z_np,self._labels,self.args.dset)
    
    def generate_from_prior(self):
        """
        generate new images by sampling from the prior p(z),
        and save images into file
        """
        if self.args.generate_from_prior:
            mu = self._model.generate_prior()
            mu = mu[:100]
            name = self.args.dset + '_prior'
            print('generate number images from prior p(z)')
            plot_grid(mu,name)

    def generate_from_posterior(self):
        """
        generate new images by sampling from posterior distribution q(z|x),
        and save images into file
        """
        if self.args.generate_from_posterior:
            x = self._dataset[:100]
            recon_x = self._model.generate_posterior(x)
            name = self.args.dset + '_posterior'
            print('generate number images from posterior p(z|x)')
            plot_grid(recon_x,name)
    
    def __call__(self):
        """
        excute the train and generate images
        """
        self.get_data()
        self.train()
        self.visualize_latent()
        self.generate_from_prior()
        self.generate_from_posterior()

if __name__ == '__main__':
    args = parser.parse_args()
    train = TrainVAE(args)
    train()

from tensorflow.python.keras import layers
from tensorflow.python.keras.models import Sequential
import tensorflow as tf
import numpy as np
import pickle 


class BiCoder(layers.Layer):
    """
    Base class for Encoder and Decoder.
    Initializes and forwards the common hidden layers.
    """
    def __init__(self,architecture='mlp',input_shape=(28*28,),units=400,activation ='relu',latent_dim=20,output_dim=28*28,filters=32,kernel_size=3,strides=2,channel_out=3,target_shape=(4,4,128)):
        super().__init__()
        self.architecture = architecture
        self.latent_dim = latent_dim
        self.output_dim = output_dim
        self.activation = activation
        self.units = units
        self.inp_shape = input_shape
        self.filters = filters
        self.kernel_size = kernel_size
        self.strides = strides
        self.channel_out = channel_out
        self.target_shape= target_shape

    
    def call(self,x):
        raise NotImplementedError('call method must be implemented by subclass.')
    



    

class Encoder(BiCoder):
    def __init__(self, architecture='mlp'):
        super().__init__(architecture=architecture)
        self.encoder = self.build_encoders()
    def build_encoders(self):
        if self.architecture == 'mlp':
            encoder = Sequential(
                                    [ 
                                    layers.InputLayer(input_shape=self.inp_shape),
                                    layers.Dense(self.units,activation=self.activation),
                                    layers.Dense(2*self.latent_dim),
                                    ]
                                    )
        elif self.architecture == 'conv':
            encoder = Sequential(
                                    [
                                    layers.InputLayer(input_shape=self.inp_shape),
                                    layers.Conv2D(
                                    filters=self.filters,   kernel_size=self.kernel_size, strides=self.strides, activation=self.activation, padding='same'),
                                    layers.Conv2D(
                                    filters=2*self.filters, kernel_size=self.kernel_size, strides=self.strides, activation=self.activation, padding='same'),
                                    layers.Conv2D(
                                    filters=4*self.filters, kernel_size=self.kernel_size, strides=self.strides, activation=self.activation, padding='same'),
                                    layers.Flatten(),
                                    layers.Dense(2*self.latent_dim)
                                    ]
                                    )
        return encoder
    
    def call(self,x):
        out = self.encoder(x)
        mu_z  = out[:,:self.latent_dim]
        log_var = out[:,self.latent_dim:]
        std = tf.math.exp(0.5*log_var)
        eps = tf.random.normal(mu_z.shape)
        z = mu_z + eps*std
        return z, mu_z, log_var

class Decoder(BiCoder):
    def __init__(self, architecture='mlp'):
        super().__init__(architecture=architecture)
        self.decoder = self.build_decoders()
    def build_decoders(self):
        if self.architecture == 'mlp':
            decoder = Sequential(
                        [
                        layers.InputLayer(input_shape=self.latent_dim),
                        layers.Dense(self.units,activation=self.activation),
                        layers.Dense(self.output_dim),
                        ]
                        )
        elif self.architecture == 'conv':
            decoder = Sequential(
                        [
                        layers.InputLayer(input_shape=(self.latent_dim,)),
                        layers.Dense(units=self.units, activation=self.activation),
                        layers.Reshape(target_shape=self.target_shape),
                        layers.Conv2DTranspose(
                            filters=self.filters*2, kernel_size=self.kernel_size, strides=2, padding='same',output_padding=0,
                            activation=self.activation),
                        layers.Conv2DTranspose(
                            filters=self.filters, kernel_size=self.kernel_size, strides=2, padding='same',output_padding=1,
                            activation=self.activation),
                        layers.Conv2DTranspose(
                            filters=self.channel_out, kernel_size=self.kernel_size, strides=2, padding='same', output_padding=1),
                        layers.Activation('linear', dtype='float32'),
                        ]
                        )
        return decoder
    
    def call(self,z):
        mu_x = self.decoder(z)

        return mu_x
    
    def sample(self,z):
        mu = self.call(z)
        std = 0.75
        eps = tf.random.normal(tf.shape(mu))
        x = mu + eps*std
        return x
    


class VAE(tf.keras.Model):  
    def __init__(self, architecture='mlp',latent_dim = 20, sigma = 0.75):
        super().__init__()
        self.architecture = architecture
        self.latent_dim = latent_dim 
        self.encoder = Encoder(self.architecture)
        self.decoder = Decoder(self.architecture)
        self.vae_loss = None
        self.sigma = sigma
        
    
    def kl_divergence(self, mu, log_var):
        return 0.5 * tf.reduce_sum(tf.square(mu) + tf.exp(log_var) - log_var - 1, axis=-1) 
    
    def log_diag_mvn(self, x, mu, log_sigma):
        sum_axes = tf.range(1, tf.rank(mu))
        k = tf.cast(tf.reduce_prod(tf.shape(mu)[1:]), x.dtype)
        logp = - 0.5 * k * tf.math.log(2*np.pi) \
               - log_sigma \
               - 0.5*tf.reduce_sum(tf.square(x - mu)/tf.math.exp(2.*log_sigma),axis=sum_axes)
        return logp
    
    def call(self,x):
        z,mu_z,log_var = self.encoder(x)        
        new_mu_x= self.decoder(z)

        kl = self.kl_divergence(mu_z,log_var)
        kl = tf.reduce_mean(kl)

        log_sigma = tf.math.log(self.sigma)
        logp = self.log_diag_mvn(x,new_mu_x,log_sigma)
        logp = tf.reduce_mean(logp)
        
        return logp - kl

    @tf.function
    def train(self, x, optimizer):
        with tf.GradientTape() as tape:
            loss = self.call(x)
            self.vae_loss = - loss
    # where ELBO is given in Equation 1
        gradients = tape.gradient(self.vae_loss, self.trainable_variables)
        optimizer.apply_gradients(zip(gradients, self.trainable_variables))

        return loss

    def generate(self,num_samples=100):
        z = tf.random.normal((num_samples, self.latent_dim))
        mu_x = self.decoder(z)

        if self.architecture == 'mlp':
            mu_x = tf.reshape(mu_x,(-1,28,28,1))
        
        generated = tf.clip_by_value(mu_x,0,1)
        return generated.numpy()

    def reconstruct(self, x):
        z, _, _ = self.encoder(x)
        mu_x = self.decoder(z)
        if self.architecture == 'mlp':
            x_recon = tf.reshape(mu_x,(-1,28,28,1))
        x_recon = tf.clip_by_value(x_recon,0,1)
        return x_recon.numpy()


from mpl_toolkits.axes_grid1 import ImageGrid
import matplotlib.pyplot as plt

optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4) 
# dataset = np.load('mnist_bw.npy')
# dataset = np.load('mnist_bw_te.npy')

# dataset = dataset.astype('float32') / 255.0
# dataset = dataset.reshape(len(dataset), 28*28)
# dataset_test = dataset_test.astype('float32') / 255.0
# dataset_test = dataset_test.reshape(len(dataset_test), 28*28)
# batch_size = 128
# train_dataset = tf.data.Dataset.from_tensor_slices(dataset).shuffle(10000).batch(128)
# test_dataset = tf.data.Dataset.from_tensor_slices(dataset_test).shuffle(10000).batch(128)


with open('minst_color.pkl', 'rb') as f:
     data_dict = pickle.load(f)
data_array = data_dict['m0']
data_array = data_array.astype(np.float32) / 255.0

vae = VAE(architecture='mlp')  # or 'conv' for convolutional version

train_data = []

for batch_x in train_dataset:
    train_data.append(batch_x.numpy())
train_data = np.concatenate(train_data,axis=0)

for epoch in range(100):
    indices = np.random.choice(len(train_data),batch_size)
    batch = tf.constant(train_data[indices])
    loss = vae.train(batch,optimizer)
    print(loss)


# batch_x = next(iter(test_dataset))
x_recon = vae.generate()
x_recon = np.squeeze(x_recon, axis=-1)

print(type(x_recon), x_recon.shape)

def plot_grid(images,N=10,C=10,figsize=(24., 28.),name='posterior'):
    fig = plt.figure(figsize=figsize)
    grid = ImageGrid(fig, 111,  # similar to subplot(111)
                     nrows_ncols=(N, C),  
                     axes_pad=0,  # pad between Axes in inch.
                     )
    for ax, im in zip(grid, images):
        # Iterating over the grid returns the Axes.
        ax.imshow(im)
        ax.set_xticks([])
        ax.set_yticks([])
    
    plt.subplots_adjust(wspace=0, hspace=0)
    plt.savefig('./xhat_bw_'+name+'.pdf')
    plt.close()
plot_grid(x_recon)
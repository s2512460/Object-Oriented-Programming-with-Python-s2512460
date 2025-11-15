from tensorflow.python.keras import layers
from tensorflow.python.keras.models import Sequential
import tensorflow as tf
import numpy as np
import argparse
import textwrap
from losses import kl_divergence, log_diag_mvn
from abc import ABC, abstractmethod

parser = argparse.ArgumentParser(prog='Train VAE on MNIST datasets',
                                    formatter_class=argparse.RawDescriptionHelpFormatter,
                                    description=textwrap.dedent('''\
                                                                           VAE
                                                            ---------------------------------------------
                                                            This VAE model is relatively simple to train, 
                                                            and their objective function stems from maximum 
                                                            likelihood estimation(MLE).
                                                            
                                                            methods:
                                                            1) train: this method trains the input dataset x,
                                                            using defined optimizer, and return the loss
                                                            2) generate: this method generates a prior p(z),and 
                                                            generate a new images through prior p(z)
                                                            3) reconstruct: this method takes in a dataset x 
                                                            ,reconstructs x and return new images.
                                                             '''),
                                    epilog=textwrap.dedent('''\
                                                                         VAE useage
                                                        --------------------------------------------- 
                                                        vae = VAE(args.type) # initialize a image type
                                                        vae.train(x) # use dataset x to train VAE
                                                        vae.genarate() # generate new images using p(z)
                                                        vae.reconstruct(x) # reconstruct x's images through the trained model.
                                                                                                
                                                        '''))

class BiCoder(layers.Layer, ABC):
    """
    base class for Encoder and Decoder
    """
    def __init__(self,type ='mlp',input_shape=(28*28,),units=400,activation ='relu',latent_dim=20,output_dim=28*28,filters=32,kernel_size=3,strides=2,channel_out=3,target_shape=(4,4,128)):
        super().__init__()
        """
        initialize all variables given by neural_networks.py
        """
        self.type = type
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


    @abstractmethod    
    def call(self):
        """
        abstract methods this method must be overrided
        """
        pass
    

class Encoder(BiCoder):
    """
    inherit variables and methods from BiCoder
    contain the specific and common behavior in encoders
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.encoder = None  

    def call(self, x):
        """
        overriding the method BiCoder has
        @param x is the input data
        @return z, mu, log_var
        """
        out = self.encoder(x)
        mu  = out[:, :self.latent_dim]
        log_var = out[:, self.latent_dim:]
        std = tf.exp(0.5 * log_var)
        eps = tf.random.normal(mu.shape)
        z = mu + eps * std

        return z, mu, log_var

class MlpEncoder(Encoder):
    """
    inherit variables and methods from Encoder
    special encoder behavior for mlp
    """
    def __init__(self, **kwargs):
        super().__init__(type="mlp", **kwargs)
        self.encoder = Sequential(
                            [ 
                            layers.InputLayer(input_shape=self.inp_shape),
                            layers.Dense(self.units,activation=self.activation),
                            layers.Dense(2*self.latent_dim),
                            ]
                            )
        

class ConvEncoder(Encoder):
    """
    inherit variables and methods from Encoder
    special encoder behavior for conv
    """
    def __init__(self, **kwargs):
        kwargs["input_shape"] = (28,28,3)
        kwargs["latent_dim"] = 50
        super().__init__(type="conv", **kwargs)       
        self.encoder = Sequential(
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

class Decoder(BiCoder):
    """
    inherit variables and methods from BiCoder
    contain the specific and common behavior in decoders
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.decoder = None  
    
    def call(self, z):
        """
        overriding the method BiCoder has
        @param x is the input data
        @return mu
        """
        mu = self.decoder(z)

        return mu

class MlpDecoder(Decoder):
    """
    inherit variables and methods from Decoder
    special dncoder behavior for mlp
    """
    def __init__(self, **kwargs):
        super().__init__(type="mlp", **kwargs)
        self.decoder = Sequential(
                            [
                            layers.InputLayer(input_shape=self.latent_dim),
                            layers.Dense(self.units,activation=self.activation),
                            layers.Dense(self.output_dim),
                            ]
                            )               


class ConvDecoder(Decoder):
    """
    inherit variables and methods from Decoder
    special dncoder behavior for convs
    """
    def __init__(self, **kwargs):
        kwargs["latent_dim"] = 50
        super().__init__(type="conv", **kwargs)  
        self.units = np.prod(self.target_shape)     
        self.decoder = Sequential(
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
                        layers.Activation('linear', dtype='float32')                    
                        ]
                        )




class VAE(tf.keras.Model):
    """
    VAE model for both mpl and conv architectures.
    train the model and get the mu from prior p(z) and the reconstrcut x from posterior p(x|z)
    """
    def __init__(self,type = 'mlp', num_samples = 100):
        """
        initialize parameters
        define encoder and decoder according to parameter type
        """
        super().__init__()
        self.parser_AVE = parser
        self.type = type
        self.vae_loss = None
        self.num_samples = num_samples

        if self.type == "mlp":
            self.encoder = MlpEncoder()
            self.decoder = MlpDecoder()
            self.latent_dim = 20
        elif self.type == "conv":
            self.encoder = ConvEncoder()
            self.decoder = ConvDecoder()
            self.latent_dim = 50


    @property
    def help(self): 
      """
      display the command-line parser help message
      """
      self.parser_AVE.print_help()
        
    def call(self,x):
        """
        compute the ELBO
        @param x input data x
        @return elbo
        """
        z, mu_z, log_var = self.encoder(x)
        mu = self.decoder(z)
        kl = kl_divergence(mu_z,log_var)
        log_sigma = tf.math.log(0.75)
        logp = log_diag_mvn(x,mu,log_sigma)
        elbo = tf.reduce_mean(logp) - tf.reduce_mean(kl)

        return elbo
    
    
    @tf.function
    def train(self, x, optimizer):
        """
        train VAE model through compute loss
        inherit self.trainable_variables and self.trainable_variables from superclass
        @param x input data for call method and get -elbo to train model
        @return vae loss
        """
        with tf.GradientTape() as tape:
            loss = self.call(x)
            self.vae_loss = - loss
            # where ELBO is given in Equation 1
        gradients = tape.gradient(self.vae_loss, self.trainable_variables)
        optimizer.apply_gradients(zip(gradients, self.trainable_variables))

        return self.vae_loss
    
    def generate_prior(self):
        """
        get the mu from prior p(z)
        """    
        p_z = tf.random.normal((self.num_samples,self.latent_dim))
        mu = self.decoder(p_z) # mlp (100, 784) 

        if self.type == 'mlp':
            mu = tf.reshape(mu,(-1,28,28,1)) # (100, 784) to (100, 28, 28, 1)
        
        return mu.numpy()
    
    def generate_posterior(self,x):
        """
        get the reconstrcut x from posterior p(x|z)
        """  
        z,_,_ = self.encoder(x)
        x_recon = self.decoder(z)

        if self.type == 'mlp':
            x_recon = tf.reshape (x_recon,(-1,28,28,1))
        
        return x_recon.numpy()
    


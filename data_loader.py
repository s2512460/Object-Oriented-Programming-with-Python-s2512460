import wget
import os
import numpy as np
import tensorflow as tf
import pickle
import subprocess


dataset = {
    'mnist_bw':{'file_name':'mnist_bw.npy',
                'url':'https://www.dropbox.com/scl/fi/fjye8km5530t9981ulrll/mnist_bw.npy?rlkey=ou7nt8t88wx1z38nodjjx6lch&st=5swdpnbr&dl=1'},
    'mnist_bw_te':{'file_name':'mnist_bw_te.npy',
                   'url':'https://www.dropbox.com/scl/fi/dj8vbkfpf5ey523z6ro43/mnist_bw_te.npy?rlkey=5msedqw3dhv0s8za976qlaoir&st=nmu00cvk&dl=1'},
    'mnist_color':{'file_name':'mnist_color.pkl',
                   'url':'https://www.dropbox.com/scl/fi/w7hjg8ucehnjfv1re5wzm/mnist_color.pkl?rlkey=ya9cpgr2chxt017c4lg52yqs9&st=ev984mfc&dl=1'},
    'mnist_color_te':{'file_name':'mnist_color_te.pkl',
                      'url':'https://www.dropbox.com/scl/fi/w08xctj7iou6lqvdkdtzh/mnist_color_te.pkl?rlkey=xntuty30shu76kazwhb440abj&st=u0hd2nym&dl=1'}               
}
class DataLoader:
    """
    load and process dataset for training VAE model
    """
    def __init__(self, dset, batch = 20, version = 'm0'):
        """
        initialize the parameters
        @param dset dataset name from dataset dictionary key, pass through command line
        @param batch the number of samples that are grouped together to train the VAE model
        @param version the version of color dataset choosen to unzip and train the model 
        """
        self.dset_name = dataset[dset]['file_name']
        self.labels = None
        self.batch = batch
        self.version = version
        self._url = dataset[dset]['url']
        self._dset_path = os.path.join(os.getcwd(), self.dset_name)
        self.data_array = None

    def download(self):
        """
        download dataset if dataset not exists
        @return dataset file name for read in load_data method
        """
        if os.path.exists(self._dset_path):
            return self.dset_name
        else:
            print('start download data')
            self.dset_name = wget.download(self._url)
            subprocess.run(["wget", self._url, "-O", self.dset_name], check=True)
            return self.dset_name
    
    def load_data(self):
        """
        load and process dataset
        scale b&w data to 0 - 1 and reshape b&w (N,784)
        """
        if self.dset_name.endswith('npy'):
            data_array = np.load(self.dset_name)
        else:
            with open(self._dset_path, 'rb') as f:
                data_dict = pickle.load(f)
                data_array = data_dict[self.version]
        data_array = np.array(data_array)

        data_shape =data_array.shape

        if np.max(data_array) > 1.0: # choose b&w dataset to scale and vectorize
            data_array = data_array.astype(np.float32)/255.0
            data_array= data_array.reshape(data_shape[0],28*28)
        else:
            data_array = data_array.astype(np.float32)

        self.data_array = data_array

        return self.data_array
    
    def get_labels(self):
        """
        get labels for test dataset to visuialize latent space z
        """
        if self.dset_name == 'mnist_bw_te.npy':
            self.labels = np.load("mnist_bw_y_te.npy")

        elif self.dset_name =='mnist_color_te.pkl':
            self.labels = np.load("mnist_color_y_te.npy")

        return self.labels
    
    def batched_data(self):
        """
    q   process data and batch data for training use
        """
        dataset = tf.data.Dataset.from_tensor_slices(self.data_array)
        dataset = dataset.batch(self.batch)

        return dataset

    def __call__(self):
        self.download()
        self.load_data()
        self.get_labels()
        return self.batched_data()




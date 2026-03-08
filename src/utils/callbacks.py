import numpy as np
import tensorflow as tf
from matplotlib import pyplot as plt

from utils.helper import Helper


class CoefficientScheduler(tf.keras.callbacks.Callback):

    def __init__(self, epochs, coefficients, annealing):
        super(CoefficientScheduler, self).__init__()


        for coef_name, cycle_attr in [
            ('alpha', '_alpha_cycle'),
            ('beta',  '_beta_cycle'),
            ('gamma', '_gamma_cycle'),
        ]:
            final_val    = coefficients[coef_name]
            start_epoch  = annealing[coef_name]['start_epoch']
            raise_epochs = annealing[coef_name]['raise_epochs']
            end_epoch    = start_epoch + raise_epochs

            cycle = np.ones(epochs) * final_val      # default: full value
            cycle[0:start_epoch] = 0.0               # hold at 0 before ramp starts
            cycle[start_epoch:end_epoch] = np.linspace(0, final_val, raise_epochs)
            setattr(self, cycle_attr, cycle)

        # alpha = coefficients['alpha']
        # beta = coefficients['beta']
        # gamma = coefficients['gamma']

        # self._alpha_cycle = np.ones(epochs) * alpha
        # self._beta_cycle = np.ones(epochs) * beta
        # self._gamma_cycle = np.ones(epochs) * gamma

        # #coef_raise = annealing['coefficients_raise']
        # #self._alpha_cycle[0:coef_raise] = np.linspace(0, alpha, coef_raise)
        # self._beta_cycle[0:coefficient_raise] = np.linspace(0, beta, coefficient_raise)
        # #self._gamma_cycle[0:coef_raise] = np.linspace(0, gamma, coef_raise)


    def on_epoch_begin(self, epoch, logs=None):
        self.model.alpha = tf.cast(self._alpha_cycle[epoch], tf.float32)
        self.model.beta = tf.cast(self._beta_cycle[epoch], tf.float32)
        self.model.gamma = tf.cast(self._gamma_cycle[epoch], tf.float32)
        print(f"Epoch {epoch} — alpha: {self._alpha_cycle[epoch]:.4f}, beta: {self._beta_cycle[epoch]:.4f}, gamma: {self._gamma_cycle[epoch]:.4f}")



# class ReconstructionPlot(tf.keras.callbacks.Callback):
#     def __init__(self, dataset, path, params):

#         sample = params['index_sample']
#         period = params['period_plot']

#         super(ReconstructionPlot, self).__init__()
#         self._data = Helper.get_sample(dataset, sample)
#         self._period = period
#         self._path = path

#     def on_epoch_end(self, epoch, logs=None):
#         if epoch % self._period == 0:
#             z, _, _ = self.model.encode(self._data)
#             reconstructed = self.model.decode(z)
#             plt.figure(figsize=(8, 5))
#             plt.plot(self._data[0], color='tab:blue', label='Original')
#             plt.plot(reconstructed[0], color='tab:orange', label='Reconstructed')
#             plt.legend()
#             plt.savefig(self._path + 'reconstruction_' + str(epoch) + '.png')
#             plt.close()

class ReconstructionPlot(tf.keras.callbacks.Callback):
    def __init__(self, dataset, path, params):

        indices = params['index_sample']
        period = params['period_plot']
        lead = params['lead']

        super(ReconstructionPlot, self).__init__()
        self._data = [Helper.get_sample(dataset, i, lead=lead) for i in indices]
        self._period = period
        self._path = path
        self._lead   = lead 

    def on_epoch_end(self, epoch, logs=None):
        if epoch % self._period == 0:
            n_samples = len(self._data)
            n_cols    = 3
            n_rows    = -(-n_samples // n_cols)   # ceiling division
            fig, axes = plt.subplots(n_rows, n_cols,
                                     figsize=(8 * n_cols, 4 * n_rows),
                                     sharex=True,
                                     sharey=True)
            axes = axes.flatten()
            for i, (ax, data) in enumerate(zip(axes, self._data)):
                z, _, _ = self.model.encode(data)
                reconstructed = self.model.decode(z)
                ax.plot(data[0], color='tab:blue', label='Original')
                ax.plot(reconstructed[0], color='tab:orange', label='Reconstructed')
                ax.set_title(f'Lead {self._lead}', fontsize=10)
                ax.legend()

            # Hide unused axes if n_samples not divisible by n_cols
            for j in range(n_samples, len(axes)):
                axes[j].set_visible(False)

            plt.tight_layout()
            plt.savefig(self._path + 'reconstruction_' + str(epoch) + '.png')
            plt.close()



class CollapseCallback(tf.keras.callbacks.Callback):
    '''
    CRED: As suggested in https://arxiv.org/pdf/1901.05534.pdf
    CRED: https://github.com/jxhe/vae-lagging-encoder/blob/cdc4eb9d9599a026bf277db74efc2ba1ec203b15/image.py#L133
    '''

    def __init__(self, data, path, aggressive=True):
        super().__init__()
        self._data = data
        self._path = path
        self._aggressive = aggressive
        self._last_mi = -np.inf

    def on_epoch_end(self, epoch, logs=None):
        mi = self.model._mi_val
        aggr = mi >= self._last_mi
        tf.print('Epoch', epoch, 'MI', mi, 'LV', self._last_mi, 'Aggressive', aggr)
        if aggr:
            self.model._decoder.trainable = False
        else:
            self.model._decoder.trainable = True
        self._last_mi = tf.identity(mi)

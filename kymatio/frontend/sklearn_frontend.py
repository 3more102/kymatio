import math

from sklearn.base import BaseEstimator, TransformerMixin


class ScatteringTransformerMixin(BaseEstimator, TransformerMixin):
    def fit(self, x=None, y=None):
        # No fitting necessary.
        return self

    def predict(self, x):
        # Each sample must contain a whole number of flattened signals.
        # Reshaping a batch without this check can merge or split samples.
        n_features = math.prod(self.shape)
        if (x.ndim == 0 or x.shape[-1] == 0 or
                x.shape[-1] % n_features != 0):
            raise ValueError(
                "Expected positive flattened feature width divisible by {}, "
                "got shape {}."
                .format(n_features, x.shape))
        batch_shape = x.shape[:-1]
        x = x.reshape((-1,) + self.shape)
        Sx = self.scattering(x)
        Sx = Sx.reshape(batch_shape + (-1,))

        return Sx

    transform = predict

    _doc_array = 'np.ndarray'
    _doc_array_n = 'n'

    _doc_alias_name = 'predict'

    _doc_alias_call = '.predict({x}.flatten())'

    _doc_frontend_paragraph = r"""

        This class inherits from `BaseEstimator` and `TransformerMixin` in
        `sklearn.base`. As a result, it supports calculating the scattering
        transform by calling the `predict` and `transform` methods. By
        extension, it can be included as part of a scikit-learn `Pipeline`."""

    _doc_sample = 'np.random.randn({shape})'

    _doc_has_shape = True

    _doc_has_out_type = False

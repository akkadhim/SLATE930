"""CTGAN module."""

import warnings
from tmu.models.classification.coalesced_classifier import TMCoalescedClassifier
from tmu.models.autoencoder.autoencoder import TMAutoEncoder
import numpy as np
import pandas as pd
from tqdm import tqdm

from ctgan.data_sampler import DataSampler
from ctgan.data_transformer_tm import DataTransformerTM
from ctgan.errors import InvalidDataError
from ctgan.base import BaseSynthesizer, random_state
from ctgan.debug_data import debug_transformed_data

class CTGANTM(BaseSynthesizer):
    """Conditional Table GAN Synthesizer.

    This is the core class of the CTGAN project, where the different components
    are orchestrated together.
    For more details about the process, please check the [Modeling Tabular data using
    Conditional GAN](https://arxiv.org/abs/1907.00503) paper.

    Args:
        embedding_dim (int):
            Size of the random sample passed to the Generator. Defaults to 128.
        generator_dim (tuple or list of ints):
            Size of the output samples for each one of the Residuals. A Residual Layer
            will be created for each one of the values provided. Defaults to (256, 256).
        discriminator_dim (tuple or list of ints):
            Size of the output samples for each one of the Discriminator Layers. A Linear Layer
            will be created for each one of the values provided. Defaults to (256, 256).
        generator_lr (float):
            Learning rate for the generator. Defaults to 2e-4.
        generator_decay (float):
            Generator weight decay for the Adam Optimizer. Defaults to 1e-6.
        discriminator_lr (float):
            Learning rate for the discriminator. Defaults to 2e-4.
        discriminator_decay (float):
            Discriminator weight decay for the Adam Optimizer. Defaults to 1e-6.
        batch_size (int):
            Number of data samples to process in each step.
        discriminator_steps (int):
            Number of discriminator updates to do for each generator update.
            From the WGAN paper: https://arxiv.org/abs/1701.07875. WGAN paper
            default is 5. Default used is 1 to match original CTGAN implementation.
        log_frequency (boolean):
            Whether to use log frequency of categorical levels in conditional
            sampling. Defaults to ``True``.
        verbose (boolean):
            Whether to have print statements for progress results. Defaults to ``False``.
        epochs (int):
            Number of training epochs. Defaults to 300.
        pac (int):
            Number of samples to group together when applying the discriminator.
            Defaults to 10.
        cuda (bool):
            Whether to attempt to use cuda for GPU computation.
            If this is False or CUDA is not available, CPU will be used.
            Defaults to ``True``.
    """

    def __init__(
        self,
        batch_size=500,
        discriminator_steps=1,
        log_frequency=True,
        verbose=False,
        epochs=300,
        pac=10
    ):
        assert batch_size % 2 == 0
        self._batch_size = batch_size
        self._discriminator_steps = discriminator_steps
        self._log_frequency = log_frequency
        self._verbose = verbose
        self._epochs = epochs
        self.pac = pac
        self._device = 'cuda'
        self._transformer = None
        self._data_sampler = None
        self._generator = None
        self.loss_values = None

    def _validate_discrete_columns(self, train_data, discrete_columns):
        """Check whether ``discrete_columns`` exists in ``train_data``.

        Args:
            train_data (numpy.ndarray or pandas.DataFrame):
                Training Data. It must be a 2-dimensional numpy array or a pandas.DataFrame.
            discrete_columns (list-like):
                List of discrete columns to be used to generate the Conditional
                Vector. If ``train_data`` is a Numpy array, this list should
                contain the integer indices of the columns. Otherwise, if it is
                a ``pandas.DataFrame``, this list should contain the column names.
        """
        if isinstance(train_data, pd.DataFrame):
            invalid_columns = set(discrete_columns) - set(train_data.columns)
        elif isinstance(train_data, np.ndarray):
            invalid_columns = []
            for column in discrete_columns:
                if column < 0 or column >= train_data.shape[1]:
                    invalid_columns.append(column)
        else:
            raise TypeError('``train_data`` should be either pd.DataFrame or np.array.')

        if invalid_columns:
            raise ValueError(f'Invalid columns found: {invalid_columns}')

    def _validate_null_data(self, train_data, discrete_columns):
        """Check whether null values exist in continuous ``train_data``.

        Args:
            train_data (numpy.ndarray or pandas.DataFrame):
                Training Data. It must be a 2-dimensional numpy array or a pandas.DataFrame.
            discrete_columns (list-like):
                List of discrete columns to be used to generate the Conditional
                Vector. If ``train_data`` is a Numpy array, this list should
                contain the integer indices of the columns. Otherwise, if it is
                a ``pandas.DataFrame``, this list should contain the column names.
        """
        if isinstance(train_data, pd.DataFrame):
            continuous_cols = list(set(train_data.columns) - set(discrete_columns))
            any_nulls = train_data[continuous_cols].isna().any().any()
        else:
            continuous_cols = [i for i in range(train_data.shape[1]) if i not in discrete_columns]
            any_nulls = pd.DataFrame(train_data)[continuous_cols].isna().any().any()

        if any_nulls:
            raise InvalidDataError(
                'CTGAN does not support null values in the continuous training data. '
                'Please remove all null values from your continuous training data.'
            )

    @random_state
    def fit_tm(self, train_data, discrete_columns=(), epochs=None):
        self._validate_discrete_columns(train_data, discrete_columns)
        self._validate_null_data(train_data, discrete_columns)
        continuous_columns = train_data.shape[1] - len(discrete_columns)

        if epochs is None:
            epochs = self._epochs
        else:
            warnings.warn(
                (
                    '`epochs` argument in `fit` method has been deprecated and will be removed '
                    'in a future version. Please pass `epochs` to the constructor instead'
                ),
                DeprecationWarning,
            )

        self._transformer = DataTransformerTM(alpha_bits=8)
        self._transformer.fit(train_data, discrete_columns)
        train_data = self._transformer.transform(train_data)
        assert np.all((train_data == 0) | (train_data == 1))
        # debug_transformed_data(train_data, len(discrete_columns), continuous_columns, self._transformer.output_info_list)
        # return

        self._data_sampler = DataSampler(
            train_data, self._transformer.output_info_list, self._log_frequency
        )

        data_dim = self._transformer.output_dimensions
        cond_dim = self._data_sampler.dim_cond_vec()
        print(f"Data dim: {data_dim}, Cond dim: {cond_dim}")
        
        output_active_dim = data_dim + cond_dim
        output_active = np.arange(output_active_dim, dtype=np.uint32)
        
        number_of_clauses = 200
        output_indices_selection = 100
        clause_indices_selection = 30
        self.tm_generator = TMAutoEncoder(
            number_of_clauses=number_of_clauses,
            T=8000,
            s=5.0,
            output_active=output_active,
            max_included_literals=3,
            accumulation=24,
            feature_negation=True,
            platform="CPU",
            output_balancing=0.5
        )
        self.tm_discriminator = TMCoalescedClassifier(
            number_of_clauses=number_of_clauses,
            T=8000,
            s=1.0,
            platform="CPU",
            weighted_clauses=True,
            focused_negative_sampling=True
        )
            
        assert self.tm_discriminator.number_of_clauses == self.tm_generator.number_of_clauses
        # assert self.tm_discriminator.clause_bank.number_of_literals == self.tm_generator.number_of_literals
        
        self.loss_values = pd.DataFrame(columns=['Epoch', 'Generator Loss', 'Distriminator Loss'])
        epoch_iterator = tqdm(range(epochs), disable=(not self._verbose))
        if self._verbose:
            description = 'Gen. ({gen:.2f}) | Discrim. ({dis:.2f})'
            epoch_iterator.set_description(description.format(gen=0, dis=0))

        steps_per_epoch = max(len(train_data) // self._batch_size, 1)
        for i in epoch_iterator:
            for id_ in tqdm(range(steps_per_epoch), desc="Steps", leave=False):
                for n in range(self._discriminator_steps):
                    fakez = np.random.randint(
                        0, 2,  
                        size=(self._batch_size, output_active.shape[0]),  # (batch_size, feature_dim)
                        dtype=np.uint32
                    )
                    
                    ''' 
                    Picks a random categorical column (uniformly).
                    Picks a category from that column (weighted by log frequency).
                    Makes the one-hot cond vector.
                    Samples real rows from the dataset matching that condition.
                    '''
                    condvec = self._data_sampler.sample_condvec(self._batch_size)
                    if condvec is None:
                        c1, m1, col, opt = None, None, None, None
                        real = self._data_sampler.sample_data(
                            train_data, self._batch_size, col, opt
                        )
                    else:
                        c1, m1, col, opt = condvec
                        fakez = np.concatenate([fakez, c1], axis=1)
                        perm = np.arange(self._batch_size)
                        np.random.shuffle(perm)
                        real = self._data_sampler.sample_data(
                            train_data, self._batch_size, col[perm], opt[perm]
                        )
                        c2 = c1[perm]

                    self.tm_generator.fit(fakez, number_of_examples=self._batch_size)
                    fakeact = self.tm_generator.predict(fakez)
                    fake_cat = fakeact

                    if c1 is not None:
                        real_cat = np.concatenate([real, c2], axis=1)
                    else:
                        real_cat = real

                    # concat and make type uint32
                    X_train = np.concatenate([real_cat, fake_cat], axis=0).astype(np.uint32)
                    Y_train = np.concatenate([
                        np.ones(real_cat.shape[0], dtype=np.uint32), 
                        np.zeros(fake_cat.shape[0], dtype=np.uint32)
                    ], axis=0)
                    self.tm_discriminator.fit(X_train, Y_train)
                    
                    fake_predict = self.tm_discriminator.predict(fake_cat).mean()
                    # real_predict = self.tm_discriminator.predict(real_cat).mean()
                    loss_d = fake_predict

                fakez = np.random.randint(
                        0, 2,  
                        size=(self._batch_size, output_active.shape[0]),  # (batch_size, feature_dim)
                        dtype=np.uint32
                    )
                condvec = self._data_sampler.sample_condvec(self._batch_size)

                if condvec is None:
                    c1, m1, col, opt = None, None, None, None
                else:
                    c1, m1, col, opt = condvec
                    fakez = np.concatenate([fakez, c1], axis=1)

                # self.tm_generator.fit(fakez, number_of_examples=(self._batch_size))
                fakeact = self.tm_generator.predict(fakez)
                fake_cat = fakeact
                
                # if condvec is None:
                #     cross_entropy = 0
                # else:
                #     cross_entropy = self._cond_loss(fakeact, c1, m1)

                loss_g = self.tm_discriminator.predict(fake_cat).mean() 

                # consider the positive and negated literals
                # for each output_active find the average weight of its clauses
                number_of_literals = self.tm_discriminator.clause_bank.number_of_literals
                assert number_of_literals == output_active_dim * 2

               # Step 1: Randomly select output indices
                output_indices = np.random.choice(output_active_dim, size=output_indices_selection, replace=False)

                # Step 2: For each output index, select positive clauses and update generator features
                for idx in output_indices:
                    clauses_indices = np.random.choice(number_of_clauses, size=clause_indices_selection, replace=False)

                    # Discriminator: get positive clause weights
                    disc_clause_weights = self.tm_discriminator.weight_banks[idx].get_weights()
                    disc_clause_weights = disc_clause_weights[disc_clause_weights > 0]
                    if disc_clause_weights.size == 0:
                        continue
                    disc_cumsum = disc_clause_weights.cumsum()
                    disc_total = disc_clause_weights.sum()
                    disc_clause_indices = np.searchsorted(disc_cumsum, disc_total * clauses_indices)

                    # Generator: get positive clause weights
                    gen_clause_weights = self.tm_generator.weight_banks[idx].get_weights()
                    gen_clause_weights = gen_clause_weights[gen_clause_weights > 0]
                    if gen_clause_weights.size == 0:
                        continue
                    gen_cumsum = gen_clause_weights.cumsum()
                    gen_total = gen_clause_weights.sum()
                    gen_clause_indices = np.searchsorted(gen_cumsum, gen_total * clauses_indices)

                    # Step 3: Update generator features for selected clauses
                    for disc_clause_index, gen_clause_index in zip(disc_clause_indices, gen_clause_indices):
                        for l in range(number_of_literals):
                            gen_ta_states = self.tm_generator.clause_bank.get_ta_state(gen_clause_index, l)
                            disc_ta_states = self.tm_discriminator.get_ta_state(disc_clause_index, l)
                            self.tm_generator.clause_bank.set_ta_state(
                                gen_clause_index, l,
                                np.round((gen_ta_states + disc_ta_states) / 2).astype(np.int32)
                            )

            epoch_loss_df = pd.DataFrame({
                'Epoch': [i],
                'Generator Loss': [loss_g],
                'Discriminator Loss': [loss_d],
            })
            if not self.loss_values.empty:
                self.loss_values = pd.concat([self.loss_values, epoch_loss_df]).reset_index(
                    drop=True
                )
            else:
                self.loss_values = epoch_loss_df

            if self._verbose:
                epoch_iterator.set_description(
                    description.format(gen=loss_g, dis=loss_d)
                )

    @random_state
    def sample(self, n, condition_column=None, condition_value=None):
        """Sample data similar to the training data.

        Choosing a condition_column and condition_value will increase the probability of the
        discrete condition_value happening in the condition_column.

        Args:
            n (int):
                Number of rows to sample.
            condition_column (string):
                Name of a discrete column.
            condition_value (string):
                Name of the category in the condition_column which we wish to increase the
                probability of happening.

        Returns:
            numpy.ndarray or pandas.DataFrame
        """
        if condition_column is not None and condition_value is not None:
            condition_info = self._transformer.convert_column_name_value_to_id(
                condition_column, condition_value
            )
            global_condition_vec = self._data_sampler.generate_cond_from_condition_column_info(
                condition_info, self._batch_size
            )
        else:
            global_condition_vec = None

        steps = n // self._batch_size + 1
        data = []
        
        data_dim = self._transformer.output_dimensions
        cond_dim = self._data_sampler.dim_cond_vec()
        output_active_dim = data_dim + cond_dim
        
        for i in range(steps):
            fakez = np.random.randint(
                0, 2,  
                size=(self._batch_size, output_active_dim),  # (batch_size, feature_dim)
                dtype=np.uint32
            )
            if global_condition_vec is not None:
                condvec = global_condition_vec.copy()
            else:
                condvec = self._data_sampler.sample_original_condvec(self._batch_size)

            if condvec is None:
                pass
            else:
                c1 = condvec
                fakez = np.concatenate([fakez, c1], axis=1)

            fakeact = self.tm_generator.predict(fakez)
            data.append(fakeact)

        data = np.concatenate(data, axis=0)
        data = data[:n]

        return self._transformer.inverse_transform(data)

    def set_device(self, device):
        """Set the `device` to be used ('GPU' or 'CPU)."""
        self._device = device
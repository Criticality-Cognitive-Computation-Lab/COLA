# Copyright 2025 BrainX Ecosystem Limited. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

import datetime
import errno
import os
import time
from datetime import timedelta
from typing import Union, Sequence, Optional, Callable

import braintrace
import brainstate
import braintools
import brainunit as u
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from brainstate.typing import ArrayLike

from general_utils import setup_logging, load_model_states, save_model_states, copy_source
from init import KaimingUniform, Orthogonal
from dataset_shd import load_shd_data


def print_model_options(logger, args):
    logger.warning(str(vars(args)))
    logger.warning(
        """
        Model Config
        ------------
        Model Type: {model_type}
        Number of layers: {nb_layers}
        Number of hidden neurons: {nb_hiddens}
        Dropout rate: {pdrop}
        Normalization: {normalization}
        Use bias: {use_bias}
    """.format(**vars(args))
    )


def print_training_options(logger, args):
    logger.warning(
        """
        Training Config
        ---------------
        Load experiment folder: {load_exp_folder}
        New experiment folder: {new_exp_folder}
        Save best model: {save_best}
        Batch size: {batch_size}
        Number of epochs: {nb_epochs}
        Start epoch: {start_epoch}
        Initial learning rate: {lr}
        Use data augmentation: {use_augm}
    """.format(**vars(args))
    )


class SpikeFunctionBoxcar(braintools.surrogate.Surrogate):
    def surrogate_grad(self, x) -> jax.Array:
        return jnp.where(jnp.abs(x) > 0.5, 0., 1.)


class Linear(brainstate.nn.Module):
    def __init__(
        self,
        in_size: Union[int, Sequence[int]],
        out_size: Union[int, Sequence[int]],
        w_init: Union[Callable, ArrayLike] = KaimingUniform(),
        b_init: Optional[Union[Callable, ArrayLike]] = braintools.init.ZeroInit(),
        w_mask: Optional[Union[ArrayLike, Callable]] = None,
        name: Optional[str] = None,
        param_type: type = braintrace.ETraceParam,
        weight_norm: bool = False,
    ):
        super().__init__(name=name)

        # input and output shape
        self.in_size = in_size
        self.out_size = out_size

        # w_mask
        w_shape = (self.in_size[-1], self.out_size[-1])
        b_shape = (self.out_size[-1],)
        self.w_mask = braintools.init.param(w_mask, w_shape)

        # weights
        params = dict(weight=braintools.init.param(w_init, w_shape, allow_none=False))
        if b_init is not None:
            params['bias'] = braintools.init.param(b_init, b_shape, allow_none=False)

        # weight + op
        if weight_norm:
            weight_fn = brainstate.nn.weight_standardization
        else:
            weight_fn = lambda x: x
        self.weight_op = param_type(
            params, op=braintrace.MatMulOp(self.w_mask, weight_fn=weight_fn)
        )

    def update(self, x):
        return self.weight_op.execute(x)


class SNN(brainstate.nn.Module):
    def __init__(
        self,
        input_shape,
        layer_sizes,
        args: brainstate.util.DotDict,
        neuron_type: str = "LIF",
        use_bias: bool = False,
        use_readout_layer: bool = True,
    ):
        super().__init__()

        # Fixed parameters
        self.args = args
        self.input_size = input_shape
        self.layer_sizes = layer_sizes
        self.num_layers = len(layer_sizes)
        self.num_outputs = layer_sizes[-1]
        self.neuron_type = neuron_type
        self.use_bias = use_bias
        self.use_readout_layer = use_readout_layer

        if neuron_type not in ["LIF", "adLIF", "RLIF", "RadLIF"]:
            raise ValueError(f"Invalid neuron type {neuron_type}")

        # Init trainable parameters
        self.snn = self._init_layers()

    def _init_layers(self):
        snn = []
        input_size = self.input_size
        snn_class = self.neuron_type + "Layer"
        cls = globals()[snn_class]

        # Hidden layers
        if self.use_readout_layer:
            num_hidden_layers = self.num_layers - 1
        else:
            num_hidden_layers = self.num_layers
        for i in range(num_hidden_layers):
            snn.append(
                cls(input_size=input_size,
                    hidden_size=self.layer_sizes[i],
                    use_bias=self.use_bias,
                    args=self.args)
            )
            input_size = self.layer_sizes[i]

        # Readout layer
        if self.use_readout_layer:
            snn.append(
                ReadoutLayer(
                    input_size=input_size,
                    hidden_size=self.layer_sizes[-1],
                    args=self.args,
                    use_bias=self.use_bias,
                )
            )

        return snn

    def update(self, x):
        # Process all layers
        for i, snn_lay in enumerate(self.snn):
            x = snn_lay(x)
        return x


class SNNExtractSpikes(brainstate.nn.Module):
    def __init__(self, net: SNN):
        super().__init__()
        self.net = net

    def update(self, x):
        outs = []
        layers = self.net.snn[:-1] if self.net.use_readout_layer else self.net.snn
        for layer in layers:
            x = layer(x)
            outs.append(x)
        return outs


class BaseLayer(brainstate.nn.Module):
    def __init__(self, args):
        super().__init__()

        self.args = args
        self.normalize = False
        if args.normalization == "batchnorm":
            self.norm = brainstate.nn.BatchNorm0d(self.hidden_size, momentum=args.momentum)
        elif args.normalization == "layernorm":
            self.norm = braintrace.nn.LayerNorm(self.hidden_size)
            self.normalize = True
        elif args.normalization in ["none", 'weightnorm']:
            pass
        else:
            raise ValueError("Unsupported normalization type")

        if args.surrogate == 'boxcar':
            self.spike_fct = SpikeFunctionBoxcar()
        elif args.surrogate == 'relu':
            self.spike_fct = braintools.surrogate.ReluGrad()
        elif args.surrogate == 'gaussian':
            self.spike_fct = braintools.surrogate.GaussianGrad()
        elif args.surrogate == 'multi_gaussian':
            self.spike_fct = braintools.surrogate.MultiGaussianGrad()
        elif args.surrogate == 'sigmoid':
            self.spike_fct = braintools.surrogate.Sigmoid()
        else:
            raise ValueError("Unsupported surrogate type")

    def apply_norm(self, Wx):
        if self.args.normalization in ['batchnorm', 'layernorm']:
            shape = Wx.shape
            Wx = self.norm(Wx.reshape(-1, Wx.shape[-1]))
            Wx = Wx.reshape(shape)
        elif self.args.normalization not in ['none', ]:
            Wx = self.norm(Wx)
        else:
            Wx = Wx
        return Wx


class LIFLayer(BaseLayer):
    def __init__(
        self,
        input_size,
        hidden_size,
        args: brainstate.util.DotDict,
        use_bias: bool = False,
    ):
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.use_bias = use_bias
        self.alpha_lim = [np.exp(-1 / 5), np.exp(-1 / 25)]
        # self.alpha_lim = [np.exp(-1 / 20), np.exp(-1 / 200)]
        super().__init__(args=args)

        # Trainable parameters
        bound = 1 / self.input_size ** 0.5
        self.W = Linear(
            self.input_size,
            self.hidden_size,
            w_init=KaimingUniform(args.inp_scale),
            b_init=braintools.init.Uniform(-bound, bound) if use_bias else None,
            weight_norm=args.normalization == 'weightnorm'
        )
        self.alpha = braintrace.ElemWiseParam(
            brainstate.random.uniform(self.alpha_lim[0], self.alpha_lim[1], size=self.hidden_size),
        )

        # Initialize dropout
        self.drop = brainstate.nn.Dropout(1 - args.pdrop)

    def update(self, x):
        Wx = self.W(x)
        Wx = self.apply_norm(Wx)
        s = brainstate.transform.for_loop(self._lif_cell, Wx)
        s = self.drop(s)
        return s

    def init_state(self, batch_size=None, **kwargs):
        size = (self.hidden_size,) if batch_size is None else (batch_size, self.hidden_size)
        if self.args.state_init == 'zero':
            self.ut = brainstate.HiddenState(jnp.zeros(size))
            self.st = brainstate.HiddenState(jnp.zeros(size))
        elif self.args.state_init == 'rand':
            self.ut = brainstate.HiddenState(brainstate.random.rand(*size))
            self.st = brainstate.HiddenState(brainstate.random.rand(*size))
        else:
            raise ValueError("Unsupported state initialization type")

    def _lif_cell(self, Wx):
        alpha = self.alpha.execute()
        alpha = jnp.clip(alpha, self.alpha_lim[0], self.alpha_lim[1])

        # Compute membrane potential (LIF)
        ut = alpha * self.ut.value - alpha * self.st.value + (1 - alpha) * Wx

        # Compute spikes with surrogate gradient
        st = self.spike_fct(ut - self.args.threshold)
        self.ut.value = ut
        self.st.value = st
        return st


class adLIFLayer(BaseLayer):
    def __init__(
        self,
        input_size,
        hidden_size,
        args: brainstate.util.DotDict,
        use_bias: bool = False,
    ):

        # Fixed parameters
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)

        super().__init__(args=args)

        self.use_bias = use_bias
        self.alpha_lim = [np.exp(-1 / 5), np.exp(-1 / 25)]
        self.beta_lim = [np.exp(-1 / 30), np.exp(-1 / 120)]
        self.a_lim = [-1.0, 1.0]
        self.b_lim = [0.0, 2.0]

        # Trainable parameters
        bound = 1 / self.input_size ** 0.5
        self.W = Linear(
            self.input_size,
            self.hidden_size,
            w_init=KaimingUniform(args.inp_scale),
            b_init=braintools.init.Uniform(-bound, bound) if use_bias else None,
            weight_norm=args.normalization == 'weightnorm'
        )
        self.alpha = braintrace.ElemWiseParam(
            brainstate.random.uniform(self.alpha_lim[0], self.alpha_lim[1], size=self.hidden_size),
        )
        self.beta = braintrace.ElemWiseParam(
            brainstate.random.uniform(self.beta_lim[0], self.beta_lim[1], size=self.hidden_size),
        )
        self.a = braintrace.ElemWiseParam(
            brainstate.random.uniform(self.a_lim[0], self.a_lim[1], size=self.hidden_size),
        )
        self.b = braintrace.ElemWiseParam(
            brainstate.random.uniform(self.b_lim[0], self.b_lim[1], size=self.hidden_size),
        )

        # Initialize dropout
        self.drop = brainstate.nn.Dropout(1 - args.pdrop)

    def update(self, x):
        Wx = self.W(x)
        Wx = self.apply_norm(Wx)
        s = brainstate.transform.for_loop(self._adlif_cell, Wx)
        s = self.drop(s)
        return s

    def init_state(self, batch_size=None, **kwargs):
        size = (self.hidden_size,) if batch_size is None else (batch_size, self.hidden_size)
        if self.args.state_init == 'zero':
            self.ut = brainstate.HiddenState(jnp.zeros(size))
            self.wt = brainstate.HiddenState(jnp.zeros(size))
            self.st = brainstate.HiddenState(jnp.zeros(size))

        elif self.args.state_init == 'rand':
            self.ut = brainstate.HiddenState(brainstate.random.rand(*size))
            self.wt = brainstate.HiddenState(brainstate.random.rand(*size))
            self.st = brainstate.HiddenState(brainstate.random.rand(*size))

        else:
            raise ValueError("Unsupported initial state type")

    def _adlif_cell(self, Wx):
        # Bound values of the neuron parameters to plausible ranges
        alpha = jnp.clip(self.alpha.execute(), min=self.alpha_lim[0], max=self.alpha_lim[1])
        beta = jnp.clip(self.beta.execute(), min=self.beta_lim[0], max=self.beta_lim[1])
        a = jnp.clip(self.a.execute(), min=self.a_lim[0], max=self.a_lim[1])
        b = jnp.clip(self.b.execute(), min=self.b_lim[0], max=self.b_lim[1])

        # Compute potential (adLIF)
        wt = beta * self.wt.value + a * self.ut.value + b * self.st.value
        ut = alpha * self.ut.value - alpha * self.st.value + (1 - alpha) * (Wx - wt)

        # Compute spikes with surrogate gradient
        st = self.spike_fct(ut - self.args.threshold)

        self.ut.value = ut
        self.wt.value = wt
        self.st.value = st
        return st


class RLIFLayer(BaseLayer):
    def __init__(
        self,
        input_size,
        hidden_size,
        args: brainstate.util.DotDict,
        use_bias: bool = False,
    ):
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        super().__init__(args=args)

        self.use_bias = use_bias
        self.alpha_lim = [np.exp(-1 / 5), np.exp(-1 / 25)]

        # Trainable parameters
        bound = 1 / self.input_size ** 0.5
        self.W = Linear(
            self.input_size,
            self.hidden_size,
            w_init=KaimingUniform(args.inp_scale),
            b_init=braintools.init.Uniform(-bound, bound) if use_bias else None,
            weight_norm=args.normalization == 'weightnorm'
        )
        # Set diagonal elements of recurrent matrix to zero
        w_mask = jnp.ones([self.hidden_size, self.hidden_size])
        w_mask = jnp.fill_diagonal(w_mask, 0, inplace=False)
        self.V = Linear(
            self.hidden_size,
            self.hidden_size,
            w_init=Orthogonal(args.rec_scale),
            b_init=None,
            w_mask=w_mask,
            weight_norm=args.normalization == 'weightnorm'
        )
        self.alpha = braintrace.ElemWiseParam(
            brainstate.random.uniform(self.alpha_lim[0], self.alpha_lim[1], size=self.hidden_size),
        )

        # Initialize dropout
        self.drop = brainstate.nn.Dropout(1 - args.pdrop)

    def update(self, x):
        Wx = self.W(x)
        Wx = self.apply_norm(Wx)
        s = brainstate.transform.for_loop(self._rlif_cell, Wx)
        s = self.drop(s)
        return s

    def init_state(self, batch_size=None, **kwargs):
        size = (self.hidden_size,) if batch_size is None else (batch_size, self.hidden_size)
        if self.args.state_init == 'zero':
            self.ut = brainstate.HiddenState(jnp.zeros(size))
            self.st = brainstate.HiddenState(jnp.zeros(size))
        elif self.args.state_init == 'rand':
            self.ut = brainstate.HiddenState(brainstate.random.rand(*size))
            self.st = brainstate.HiddenState(brainstate.random.rand(*size))
        else:
            raise ValueError('Not supported state initialization type')

    def _rlif_cell(self, Wx):
        # Bound values of the neuron parameters to plausible ranges
        alpha = jnp.clip(self.alpha.execute(), min=self.alpha_lim[0], max=self.alpha_lim[1])

        # Compute membrane potential (RLIF)
        ut = alpha * self.ut.value - alpha * self.st.value + (1 - alpha) * (Wx + self.V(self.st.value))

        # Compute spikes with surrogate gradient
        st = self.spike_fct(ut - self.args.threshold)

        self.ut.value = ut
        self.st.value = st
        return st


class RadLIFLayer(BaseLayer):
    def __init__(
        self,
        input_size,
        hidden_size,
        args: brainstate.util.DotDict,
        use_bias: bool = False,
    ):

        # Fixed parameters
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        super().__init__(args=args)

        self.use_bias = use_bias
        self.alpha_lim = [np.exp(-1 / 5), np.exp(-1 / 25)]
        self.beta_lim = [np.exp(-1 / 30), np.exp(-1 / 120)]
        self.a_lim = [-1.0, 1.0]
        self.b_lim = [0.0, 2.0]

        # Trainable parameters
        bound = 1 / self.input_size ** 0.5
        self.W = Linear(
            self.input_size,
            self.hidden_size,
            w_init=KaimingUniform(args.inp_scale),
            b_init=braintools.init.Uniform(-bound, bound) if use_bias else None,
            weight_norm=args.normalization == 'weightnorm'
        )
        # Set diagonal elements of recurrent matrix to zero
        w_mask = jnp.ones([self.hidden_size, self.hidden_size])
        w_mask = jnp.fill_diagonal(w_mask, 0, inplace=False)
        self.V = Linear(
            self.hidden_size,
            self.hidden_size,
            w_init=Orthogonal(args.rec_scale),
            b_init=None,
            w_mask=w_mask,
            weight_norm=args.normalization == 'weightnorm'
        )
        self.alpha = braintrace.ElemWiseParam(
            brainstate.random.uniform(self.alpha_lim[0], self.alpha_lim[1], size=self.hidden_size),
        )
        self.beta = braintrace.ElemWiseParam(
            brainstate.random.uniform(self.beta_lim[0], self.beta_lim[1], size=self.hidden_size),
        )
        self.a = braintrace.ElemWiseParam(
            brainstate.random.uniform(self.a_lim[0], self.a_lim[1], size=self.hidden_size),
        )
        self.b = braintrace.ElemWiseParam(
            brainstate.random.uniform(self.b_lim[0], self.b_lim[1], size=self.hidden_size),
        )

        # Initialize dropout
        self.drop = brainstate.nn.Dropout(1 - args.pdrop)

    def update(self, x):
        Wx = self.W(x)
        Wx = self.apply_norm(Wx)
        s = brainstate.transform.for_loop(self._lif_cell, Wx)
        s = self.drop(s)
        return s

    def init_state(self, batch_size=None, **kwargs):
        size = (self.hidden_size,) if batch_size is None else (batch_size, self.hidden_size)
        if self.args.state_init == 'zero':
            self.ut = brainstate.HiddenState(jnp.zeros(size))
            self.wt = brainstate.HiddenState(jnp.zeros(size))
            self.st = brainstate.HiddenState(jnp.zeros(size))
        elif self.args.state_init == 'rand':
            self.ut = brainstate.HiddenState(brainstate.random.rand(*size))
            self.wt = brainstate.HiddenState(brainstate.random.rand(*size))
            self.st = brainstate.HiddenState(brainstate.random.rand(*size))
        else:
            raise ValueError("Unsupported state_init type")

    def _lif_cell(self, Wx):
        # Bound values of the neuron parameters to plausible ranges
        alpha = jnp.clip(self.alpha.execute(), min=self.alpha_lim[0], max=self.alpha_lim[1])
        beta = jnp.clip(self.beta.execute(), min=self.beta_lim[0], max=self.beta_lim[1])
        a = jnp.clip(self.a.execute(), min=self.a_lim[0], max=self.a_lim[1])
        b = jnp.clip(self.b.execute(), min=self.b_lim[0], max=self.b_lim[1])

        # Compute potential (RadLIF)
        wt = beta * self.wt.value + a * self.ut.value + b * self.st.value
        ut = alpha * self.ut.value - alpha * self.st.value + (1 - alpha) * (Wx + self.V(self.st.value) - wt)

        # Compute spikes with surrogate gradient
        st = self.spike_fct(ut - self.args.threshold)

        self.ut.value = ut
        self.wt.value = wt
        self.st.value = st
        return st


class ReadoutLayer(BaseLayer):
    def __init__(
        self,
        input_size,
        hidden_size,
        args: brainstate.util.DotDict,
        use_bias: bool = False,
    ):
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        super().__init__(args=args)
        self.use_bias = use_bias
        self.alpha_lim = [np.exp(-1 / 5), np.exp(-1 / 25)]

        # Trainable parameters
        bound = 1 / self.input_size ** 0.5
        self.W = braintrace.nn.Linear(
            self.input_size,
            self.hidden_size,
            b_init=braintools.init.Uniform(-bound, bound) if use_bias else None
        )
        self.alpha = braintrace.ElemWiseParam(
            brainstate.random.uniform(self.alpha_lim[0], self.alpha_lim[1], size=self.hidden_size),
        )

        # Initialize dropout
        self.drop = brainstate.nn.Dropout(1 - args.pdrop)

    def update(self, x):
        Wx = self.W(x)
        Wx = self.apply_norm(Wx)
        s = brainstate.transform.for_loop(self._readout_cell, Wx)
        return s

    def init_state(self, batch_size=None, **kwargs):
        size = (self.hidden_size,) if batch_size is None else (batch_size, self.hidden_size)
        self.ut = brainstate.HiddenState(jnp.zeros(size))

    def _readout_cell(self, Wx):
        # Bound values of the neuron parameters to plausible ranges
        alpha = jnp.clip(self.alpha.execute(), min=self.alpha_lim[0], max=self.alpha_lim[1])

        # Compute potential (LIF)
        ut = alpha * self.ut.value + (1 - alpha) * Wx
        self.ut.value = ut
        return ut
        # out = self.out.value + brainstate.functional.softmax(ut)
        # return out


class Experiment(brainstate.util.PrettyObject):
    """
    Class for training and testing models (ANNs and SNNs) on all four
    datasets for speech command recognition (shd, ssc, hd and sc).
    """

    def __init__(self, args):
        self.args = args

        # New model config
        self.net_type = args.model_type
        self.nb_layers = args.nb_layers
        self.nb_hiddens = args.nb_hiddens
        self.pdrop = args.pdrop
        self.normalization = args.normalization
        self.use_bias = args.use_bias

        # Training config
        self.load_exp_folder = args.load_exp_folder
        self.new_exp_folder = args.new_exp_folder
        self.save_best = args.save_best
        self.batch_size = args.batch_size
        self.nb_epochs = args.nb_epochs
        self.start_epoch = args.start_epoch
        self.lr = args.lr
        self.use_augm = args.use_augm

        # Initialize logging and output folders
        self.init_exp_folders()
        self.logger = setup_logging(os.path.join(self.log_dir, 'exp.log'))
        print_model_options(self.logger, args)
        print_training_options(self.logger, args)
        copy_source(self.log_dir)

        # Initialize dataloaders and model
        self.init_dataset()
        self.init_model()

        # Define optimizer
        self.trainable_weights = self.net.states(brainstate.ParamState)
        lr = braintools.optim.StepLR(self.lr, step_size=args.lr_step_size, gamma=args.lr_step_gamma)
        self.optimizer = braintools.optim.Adam(lr)
        self.optimizer.register_trainable_weights(self.trainable_weights)

    def f_train(self):
        """
        This function performs model training with the configuration
        specified by the class initialization.
        """
        # Initialize best accuracy
        best_epoch, best_acc, patience_counter = 0, 0, 0

        # Loop over epochs (training + validation)
        self.logger.warning("\n------ Begin training ------\n")
        for e in range(best_epoch + 1, best_epoch + self.nb_epochs + 1):
            train_acc = self.train_one_epoch(e)
            best_epoch, best_acc, patience_counter = self.valid_one_epoch(e, best_epoch, best_acc, patience_counter)
            self.optimizer.lr.step_epoch()
            if patience_counter >= self.args.patience and train_acc > self.args.train_threshold:
                self.logger.warning(f"Early stopping at epoch {e}!")
                break

        self.logger.warning(f"\nBest valid acc at epoch {best_epoch}: {best_acc}\n")
        self.logger.warning("\n------ Training finished ------\n")

        # Loading best model
        if self.save_best:
            load_model_states(f"{self.checkpoint_dir}/best_model.pth", self.net)
            self.logger.warning(f"Loading best model, epoch={best_epoch}, valid acc={best_acc}")
        else:
            self.logger.warning(
                "Cannot load best model because save_best option is "
                "disabled. Model from last epoch is used for testing."
            )

        # Test trained model
        self.test_one_epoch(self.valid_loader)
        self.logger.warning("\nThis dataset uses the same split for validation and testing.\n")

    def f_test(self, n_fig=5):
        data = iter(self.valid_loader)

        for _ in range(2):
            x, y = next(data)

            # validation
            x = jnp.asarray(x)
            print(x.shape)
            outs = self._validate(x)
            outs = jax.tree.map(np.asarray, outs)
            outs = [x] + outs

            # visualization
            fig, gs = braintools.visualize.get_figure(len(outs), n_fig, 3, 3)
            for i, out in enumerate(outs):
                for i_img in range(n_fig):
                    fig.add_subplot(gs[i, i_img])
                    spikes = out[i_img]  # [time, neurons]
                    spikes = np.reshape(spikes, (spikes.shape[0], -1))
                    # Create a raster plot of spikes
                    neuron_indices = np.where(spikes > 0)
                    plt.scatter(neuron_indices[0], neuron_indices[1], s=1, c='black', marker='|')
                    plt.ylabel('Neuron Index')
                    plt.xlabel('Time Step')
                    plt.title(f'Sample {i_img}, Layer {i}')
            plt.show()
            plt.close()

    def _validate(self, inputs):
        inputs = self._process_input(inputs)

        # add environment context
        model = brainstate.nn.EnvironContext(SNNExtractSpikes(self.net), fit=False)

        # assume the inputs have shape (time, batch, features, ...)
        n_time, n_batch = inputs.shape[:2]
        brainstate.nn.vmap_init_all_states(model, state_tag='hidden', axis_size=n_batch)
        # forward propagation
        outs = model(inputs)

        return outs

    def _loss(self, predictions, targets):
        return braintools.metric.softmax_cross_entropy_with_integer_labels(predictions, targets).mean()

    def _acc(self, predictions, target):
        if target.ndim == 2:
            return jnp.mean(jnp.equal(jnp.argmax(target, axis=1), jnp.argmax(predictions, axis=1)))
        return jnp.mean(jnp.equal(target, jnp.argmax(predictions, axis=1)))

    def _process_input(self, inputs):
        inputs = u.math.flatten(jnp.asarray(inputs), start_axis=2)
        inputs = inputs.transpose((1, 0, 2))  # [n_time, n_batch, n_feature]
        return inputs

    @brainstate.transform.jit(static_argnums=0)
    def predict(self, inputs: jax.Array, targets: jax.Array):
        inputs = self._process_input(inputs)

        # add environment context
        model = brainstate.nn.EnvironContext(self.net, fit=False)

        # assume the inputs have shape (time, batch, features, ...)
        n_time, n_batch = inputs.shape[:2]
        brainstate.nn.vmap_init_all_states(model, state_tag='hidden', axis_size=n_batch)

        # forward propagation
        outs = model(inputs)
        outs = outs.sum(axis=0)
        # outs = outs[-1]

        # loss
        loss = self._loss(outs, targets)

        # accuracy
        acc = self._acc(outs, targets)
        return acc, loss

    @brainstate.transform.jit(static_argnums=0)
    def bptt_train(self, inputs, targets):
        inputs = self._process_input(inputs)

        brainstate.nn.vmap_init_all_states(self.net, state_tag='hidden', axis_size=inputs.shape[1])
        model = brainstate.nn.EnvironContext(self.net, fit=True)

        def _bptt_grad_step():
            outs = model(inputs)
            outs = outs.sum(axis=0)
            # outs = outs[-1]
            loss = self._loss(outs, targets)
            return loss, outs

        # gradients
        grads, loss, outs = brainstate.transform.grad(
            _bptt_grad_step, self.trainable_weights, has_aux=True, return_value=True
        )()

        # optimization
        self.optimizer.update(grads)

        # accuracy
        acc = self._acc(outs, targets)
        return acc, loss

    def init_exp_folders(self):
        """
        This function defines the output folders for the experiment.
        """

        # Use given path for new model folder
        exp_folder = self.new_exp_folder if self.new_exp_folder is not None else './'
        # Generate a path for new model from chosen config
        if self.args.method == 'esd-rtrl':
            outname = f'{exp_folder}/{self.args.method}_{self.args.etrace_decay}_{self.args.dataset}/'
        else:
            outname = f'{exp_folder}/{self.args.method}_{self.args.dataset}/'
        outname = outname + self.net_type + "_"
        outname += str(self.nb_layers) + "lay" + str(self.nb_hiddens)
        outname += "_drop" + str(self.pdrop) + "_" + str(self.normalization)
        outname += "_bias" if self.use_bias else "_nobias"
        outname += "_lr" + str(self.lr)
        exp_folder = f"{outname.replace('.', '_')}/{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}/"

        # For a new model check that out path does not exist
        os.makedirs(exp_folder, exist_ok=True)

        # Create folders to store experiment
        self.log_dir = exp_folder
        self.checkpoint_dir = exp_folder
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)
        if not os.path.exists(self.checkpoint_dir):
            os.makedirs(self.checkpoint_dir)


        self.exp_folder = exp_folder

    def init_dataset(self):
        """
        This function prepares dataloaders for the desired dataset.
        """
        results = load_shd_data(self.args)

        self.nb_inputs = results['in_shape']
        self.nb_outputs = results['out_shape']

        self.train_loader = results['train_loader']
        self.valid_loader = results['test_loader']
        if self.use_augm:
            self.logger.warning("\nEventProp-style data augmentation enabled for SHD.\n")

    def init_model(self):
        """
        This function either loads pretrained model or builds a
        new model (ANN or SNN) depending on chosen config.
        """
        layer_sizes = [self.nb_hiddens] * (self.nb_layers - 1) + [self.nb_outputs]

        if self.net_type in ["LIF", "adLIF", "RLIF", "RadLIF"]:
            self.net = SNN(
                input_shape=self.nb_inputs,
                layer_sizes=layer_sizes,
                neuron_type=self.net_type,
                args=self.args,
                use_bias=self.use_bias,
                use_readout_layer=True,
            )

        else:
            raise ValueError(f"Invalid model type {self.net_type}")

        table, _ = brainstate.nn.count_parameters(self.net, return_table=True)
        self.logger.warning('\n' + str(table))

    def train_one_epoch(self, e):
        """
        This function trains the model with a single pass over the
        training split of the dataset.
        """
        start = time.time()
        losses, accs = [], []

        train_dataset = getattr(self.train_loader, "dataset", None)
        if train_dataset is not None and hasattr(train_dataset, "refresh_epoch") and self.args.use_augm:
            if e % self.args.aug_step_freq == 0:
                train_dataset.refresh_epoch(epoch_seed=e)

        # Loop over batches from train set
        for step, (x, y) in enumerate(self.train_loader):
            # Forward pass through network
            x = jnp.asarray(x)  # images:[bs, 1, 28, 28]
            y = jnp.asarray(y)
            acc, loss = self.bptt_train(x, y)
            losses.append(loss)
            accs.append(acc)

        # Learning rate of whole epoch
        current_lr = self.optimizer.current_lr
        self.logger.warning(f"Epoch {e}: lr={current_lr}")

        # Train loss of whole epoch
        train_loss = np.mean(losses)
        self.logger.warning(f"Epoch {e}: train loss={train_loss}")

        # Train accuracy of whole epoch
        train_acc = np.mean(accs)
        self.logger.warning(f"Epoch {e}: train acc={train_acc}")

        end = time.time()
        elapsed = str(timedelta(seconds=end - start))
        self.logger.warning(f"Epoch {e}: train elapsed time={elapsed}")
        return train_acc

    def valid_one_epoch(self, e, best_epoch, best_acc, patience_counter):
        """
        This function tests the model with a single pass over the
        validation split of the dataset.
        """
        losses, accs = [], []

        # Loop over batches from validation set
        for step, (x, y) in enumerate(self.valid_loader):
            # Forward pass through network
            x = jnp.asarray(x)  # images:[bs, 1, 28, 28]
            y = jnp.asarray(y)
            acc, loss = self.predict(x, y)
            losses.append(loss)
            accs.append(acc)

        # Validation loss of whole epoch
        valid_loss = np.mean(losses)
        self.logger.warning(f"Epoch {e}: valid loss={valid_loss}")

        # Validation accuracy of whole epoch
        valid_acc = np.mean(accs)
        self.logger.warning(f"Epoch {e}: valid acc={valid_acc}")

        # Update the best epoch and accuracy
        if valid_acc > best_acc:
            best_acc = valid_acc
            best_epoch = e
            patience_counter = 0
            self.logger.warning('New best model found!')

            # Save best model
            if self.save_best:
                save_model_states(
                    f"{self.checkpoint_dir}/best_model.pth", self.net, valid_acc=best_acc, epoch=best_epoch)
                self.logger.warning(f"\nBest model saved with valid acc={valid_acc}")
        else:
            self.logger.warning('No improvement.')
            patience_counter += 1
            if patience_counter % self.args.patience == self.args.patience // 2:
                self.logger.warning('Learning rate reduced by a factor of 0.2 due to lack of improvement.')

        self.logger.warning("\n-----------------------------\n")

        return best_epoch, best_acc, patience_counter

    def test_one_epoch(self, test_loader):
        """
        This function tests the model with a single pass over the
        testing split of the dataset.
        """
        losses, accs = [], []
        epoch_spike_rate = 0

        self.logger.warning("\n------ Begin Testing ------\n")

        # Loop over batches from test set
        for step, (x, y) in enumerate(test_loader):
            # Forward pass through network
            x = jnp.asarray(x)  # images:[bs, 1, 28, 28]
            y = jnp.asarray(y)
            acc, loss = self.predict(x, y)
            losses.append(loss)
            accs.append(acc)

        # Test loss
        test_loss = np.mean(losses)
        self.logger.warning(f"Test loss={test_loss}")

        # Test accuracy
        test_acc = np.mean(accs)
        self.logger.warning(f"Test acc={test_acc}")

        self.logger.warning("\n-----------------------------\n")

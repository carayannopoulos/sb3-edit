from stable_baselines3.common.policies import ActorCriticPolicy, BasePolicy
from stable_baselines3.common.distributions import (
    BernoulliDistribution,
    CategoricalDistribution,
    DiagGaussianDistribution,
    Distribution,
    MultiCategoricalDistribution,
    StateDependentNoiseDistribution,
    make_proba_distribution,
)
from stable_baselines3.common.preprocessing import (
    get_action_dim,
    is_image_space,
    maybe_transpose,
    preprocess_obs,
    get_flattened_obs_dim,
)
from stable_baselines3.common.torch_layers import (
    BaseFeaturesExtractor,
    CombinedExtractor,
    FlattenExtractor,
    MlpExtractor,
    NatureCNN,
    create_mlp,
)
from stable_baselines3.common.type_aliases import PyTorchObs, Schedule
from stable_baselines3.common.utils import (
    get_device,
    is_vectorized_observation,
    obs_as_tensor,
)
from stable_baselines3.common.type_aliases import TensorDict
from gymnasium import spaces
import warnings
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Union, Any
from collections import OrderedDict
import numpy as np
from functools import partial
import copy

# from tensordict import TensorDict


class GeneralisedMlpExtractor(nn.Module):
    """
    Constructs an MLP that receives the output from a previous features extractor (i.e. a CNN) or directly
    the observations (if no features extractor is applied) as an input and outputs a latent representation
    for the policy or a value network.

    The ``net_arch`` parameter allows to specify the amount and size of the hidden layers.
    It is a list of layer sizes.

    .. note::
        If a key is not specified or an empty list is passed ``[]``, a linear network will be used.

    :param feature_dim: Dimension of the feature vector (can be the output of a CNN)
    :param net_arch: The specification of the policy or value networks.
        See above for details on its formatting.
    :param activation_fn: The activation function to use for the networks.
    :param device: PyTorch device.
    """

    def __init__(
        self,
        feature_dim: int,
        net_arch: list[int],
        activation_fn: type[nn.Module],
        device: Union[th.device, str] = "auto",
    ) -> None:
        super().__init__()
        device = get_device(device)
        net: list[nn.Module] = []
        last_layer_dim = feature_dim

        # Iterate through the policy layers and build the policy net
        for curr_layer_dim in net_arch:
            net.append(nn.Linear(last_layer_dim, curr_layer_dim))
            net.append(activation_fn())
            last_layer_dim = curr_layer_dim
        # Iterate through the value layers and build the value net

        # Save dim, used to create the distributions
        self.latent_dim = last_layer_dim

        # Create networks
        # If the list of layers is empty, the network will just act as an Identity module
        self.net = nn.Sequential(*net).to(device)

    def forward(self, features: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
        """
        :return: latent of the specified network.
        """
        # print("generalised mlp extractor")
        for name, layer in self.net.named_children():
            # print(f"name: {name}, layer: {layer}, features: {features.shape}")
            features = layer(features)
        return features


class CNNExtractor(BaseFeaturesExtractor):
    """
    CNN extractor for multi-head policy.
    This is a flexible CNN extractor that can be used to extract features from images.
    It is used to extract features from the observation space.
    The architecture is defined by the n_channels, kernel_sizes, strides, and paddings lists.
    The features_dim is the number of features to extract.
    The activation_fn is the activation function to use.
    The observation_space is the observation space to extract features from.
    The normalized_image is a boolean indicating if the image is normalized.
    """

    def __init__(
        self,
        observation_space: spaces.Box,
        normalized_image: bool = False,
        activation_fn: type[nn.Module] = nn.ReLU,
        n_channels: list[int] = [32, 64, 64],
        kernel_sizes: list[int] = [8, 4, 3],
        strides: list[int] = [4, 2, 1],
        paddings: list[int] = [0, 0, 0],
        features_dim: int = 64,
    ) -> None:

        # Check that the observation space is a box
        assert isinstance(observation_space, spaces.Box), (
            "CNNExtractor must be used with a gym.spaces.Box ",
            f"observation space, not {observation_space}",
        )
        super().__init__(observation_space, features_dim)
        # We assume CxHxW images (channels first)
        # Re-ordering will be done by pre-preprocessing or wrapper

        # Check that the architecture lists are of the same length
        assert (
            len(n_channels) == len(kernel_sizes) == len(strides) == len(paddings)
        ), "All architecture lists must be of the same length"

        # Get the number of input channels
        n_input_channels = (
            observation_space.shape[0] if len(observation_space.shape) == 3 else 1
        )

        # print(f"n_input_channels: {n_input_channels}")

        # Initialize the architecture dictionary
        self.arch_dict = {
            "conv1": nn.Conv2d(
                n_input_channels,
                n_channels[0],
                kernel_size=kernel_sizes[0],
                stride=strides[0],
                padding=paddings[0],
            ),
            "act1": activation_fn(),
        }

        # Add the rest of the architecture
        for i in range(1, len(n_channels)):
            self.arch_dict[f"conv{i+1}"] = nn.Conv2d(
                n_channels[i - 1],
                n_channels[i],
                kernel_size=kernel_sizes[i],
                stride=strides[i],
                padding=paddings[i],
            )
            self.arch_dict[f"act{i+1}"] = activation_fn()

        # Add the flatten layer
        self.arch_dict["flatten"] = nn.Flatten()

        # Create the CNN
        self.cnn = nn.Sequential(OrderedDict(self.arch_dict))

        # Compute shape by doing one forward pass
        # print(f"observation_space.shape: {observation_space.shape}")
        with th.no_grad():
            s = observation_space.sample()[None]
            # print(f"s: {s.shape}")
            test = self.cnn(th.as_tensor(s).float())
            # print(f"test: {test.shape}")
            n_flatten = test.shape[1]

        self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.ReLU())

    def forward(self, observations: th.Tensor) -> th.Tensor:
        # x = self.cnn(observations)
        if observations.ndim == 3:
            x = observations.unsqueeze(0)
        else:
            x = observations
        x = self.cnn(x)
        # for name, layer in self.cnn.named_children():
        #     x = layer(x)
        #     print(f"name: {name}, layer: {layer}, x: {x.shape}")
        return self.linear(x)


class FNNExtractor(BaseFeaturesExtractor):
    """
    FNN extractor for multi-head policy.
    This is a flexible FNN extractor that can be used to extract features from the observation space.
    The architecture is defined by the net_arch list.
    The features_dim is the number of features to extract.
    """

    def __init__(
        self,
        observation_space: spaces.Box,
        features_dim: int = 64,
        net_arch: list[int] = [64, 64],
        activation_fn: type[nn.Module] = nn.ReLU,
    ):
        super().__init__(observation_space, features_dim=features_dim)

        # Initialize the FNN dictionary
        # print(f"observation_space.shape: {observation_space.shape}")
        # print(f"net_arch: {net_arch}")
        # print(f"features_dim: {features_dim}")
        fnn_dict = {
            "linear1": nn.Linear(observation_space.shape[1], net_arch[0]),
            "act1": activation_fn(),
        }

        # Add the rest of the architecture
        for i in range(1, len(net_arch)):
            fnn_dict[f"linear{i+1}"] = nn.Linear(net_arch[i - 1], net_arch[i])
            fnn_dict[f"act{i+1}"] = activation_fn()
        fnn_dict["linear_out"] = nn.Linear(net_arch[-1], features_dim)
        fnn_dict["flatten"] = nn.Flatten()
        self.fnn = nn.Sequential(OrderedDict(fnn_dict))

    def forward(self, observations: th.Tensor) -> th.Tensor:
        # print(f"observations: {observations.shape}")
        for name, layer in self.fnn.named_children():
            # print(f"name: {name}, layer: {layer}, observations: {observations.shape}")
            observations = layer(observations)
            # print(f"name: {name}, layer: {layer}, observations: {observations.shape}")
        return observations


class MultiHeadFeaturesExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: spaces.Dict, arch: dict):
        super().__init__(observation_space, features_dim=1)

        self.arch = arch

        # Initialize the extractors dictionary
        extractors = {}

        # Initialize the total concat size
        total_concat_size = 0

        # Iterate over the observation space
        for key, subspace in observation_space.spaces.items():
            # Get the architecture dictionary
            arch_dict = arch[key]

            # print(f"key: {key}, subspace: {subspace}")

            # Add the CNN extractor
            if arch_dict["type"] == "cnn":
                extractors[key] = CNNExtractor(
                    subspace,
                    activation_fn=arch_dict["activation_fn"],
                    n_channels=arch_dict["n_channels"],
                    kernel_sizes=arch_dict["kernel_sizes"],
                    strides=arch_dict["strides"],
                    paddings=arch_dict["paddings"],
                    features_dim=arch_dict["features_dim"],
                )
                total_concat_size += arch_dict["features_dim"]

            # Add the FNN extractor
            elif arch_dict["type"] == "fnn":
                extractors[key] = FNNExtractor(
                    subspace,
                    features_dim=arch_dict["features_dim"],
                    net_arch=arch_dict["net_arch"],
                    activation_fn=arch_dict["activation_fn"],
                )
                total_concat_size += arch_dict["features_dim"]

            # Add the flatten extractor
            elif arch_dict["type"] == "flatten":
                extractors[key] = nn.Flatten()
                total_concat_size += get_flattened_obs_dim(subspace)

            else:
                raise ValueError(f"Invalid architecture type: {arch_dict['type']}")

        self.extractors = nn.ModuleDict(extractors)

        # Update the features dim manually
        self._features_dim = total_concat_size

    def forward(self, observations: TensorDict) -> th.Tensor:
        encoded_tensor_list = []
        for key, extractor in self.extractors.items():
            # print(
            #     f"key: {key}, observations[key]: {observations[key].shape}, extractor: {extractor}"
            # )
            encoded_tensor_list.append(extractor(observations[key]))
            # print(f"{key}: {encoded_tensor_list[-1].shape}")
            # print(f"observations[key]: {observations[key].shape}")
            # print(f"extractor: {extractor}")
        return th.cat(encoded_tensor_list, dim=1)


class MultiHeadActorCriticPolicy(BasePolicy):
    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        lr_schedule: Schedule,
        sample_order: list[str],
        autoregressive_dict: dict[str, list[str]] = {},
        net_arch: Optional[Union[list[int], dict[str, list[list[int]]]]] = None,
        activation_fn: Union[type[nn.Module], dict[str, type[nn.Module]]] = nn.Tanh,
        ortho_init: bool = True,
        use_sde: bool = False,
        log_std_init: float = 0.0,
        full_std: bool = True,
        use_expln: bool = False,
        squash_output: bool = False,
        features_extractor_class: type[BaseFeaturesExtractor] = FlattenExtractor,
        features_extractor_kwargs: Optional[dict[str, Any]] = None,
        share_features_extractor: bool = True,
        normalize_images: bool = True,
        optimizer_class: type[th.optim.Optimizer] = th.optim.Adam,
        optimizer_kwargs: Optional[dict[str, Any]] = None,
        mask_env: bool = True,
    ):
        """
        :param observation_space: The observation space
        :param action_space: The action space
        :param lr_schedule: The learning rate schedule
        :param sample_order: The order in which to sample the actions
        :param autoregressive_dict: A dictionary of autoregressive dependencies between actions
        :param net_arch: The network architecture
        :param activation_fn: The activation function
        :param ortho_init: Whether to use orthogonal initialization
        :param use_sde: Whether to use state dependent exploration
        :param log_std_init: The initial log standard deviation
        :param full_std: Whether to use full standard deviation
        :param use_expln: Whether to use expln activation function
        :param squash_output: Whether to squash the output
        :param features_extractor_class: The features extractor class
        :param features_extractor_kwargs: The features extractor kwargs
        :param share_features_extractor: Whether to share the features extractor
        :param normalize_images: Whether to normalize the images
        :param optimizer_class: The optimizer class
        :param optimizer_kwargs: The optimizer kwargs
        :param mask_env: Whether to use a mask environment
        """

        self.forward_debug_log = "MultiHeadActorCriticPolicy_forward_debug.csv"
        self.evaluate_actions_debug_log = (
            "MultiHeadActorCriticPolicy_evaluate_actions_debug.csv"
        )
        # with open(self.forward_debug_log, "w") as f:
        #     f.write("step,key,action,log_prob\n")
        # with open(self.evaluate_actions_debug_log, "w") as f:
        #     f.write("step,key,obs0,obs1,obs2,obs3,action,log_prob,entropy\n")
        self.forward_step = 0
        self.evaluate_actions_step = 0

        if optimizer_kwargs is None:
            optimizer_kwargs = {}
            # Small values to avoid NaN in Adam optimizer
            if optimizer_class == th.optim.Adam:
                optimizer_kwargs["eps"] = 1e-5

        super().__init__(
            observation_space,
            action_space,
            features_extractor_class,
            features_extractor_kwargs,
            optimizer_class=optimizer_class,
            optimizer_kwargs=optimizer_kwargs,
            squash_output=squash_output,
            normalize_images=normalize_images,
        )

        self.mask_env = mask_env

        assert isinstance(self.action_space, spaces.Dict), "Action space must be a Dict"
        self.action_heads = len(self.action_space.spaces)

        # Default network architecture, from stable-baselines
        if net_arch is None:
            net_arch = {
                "vf": [64, 64],
                "pi": {f"{i}": [64, 64] for i in self.action_space.spaces.keys()},
            }

        elif isinstance(net_arch, list):
            net_arch = {
                "pi": {f"{i}": net_arch for i in self.action_space.spaces.keys()},
                "vf": net_arch,
            }

        elif isinstance(net_arch["pi"], list):
            net_arch["pi"] = {
                f"{i}": net_arch["pi"] for i in self.action_space.spaces.keys()
            }

        # turn activation_fn into a dict
        if isinstance(activation_fn, type):
            activation_fn = {
                "pi": {f"{i}": activation_fn for i in self.action_space.spaces.keys()},
                "vf": activation_fn,
            }

        self.net_arch = net_arch
        self.activation_fn = activation_fn
        self.ortho_init = ortho_init

        # check that autorgressive dependencies are valid
        for key in self.action_space.spaces.keys():
            # check that the key is in the action space
            if key not in autoregressive_dict:
                autoregressive_dict[key] = []

            else:
                # get dependencies
                dependencies = autoregressive_dict[key]
                # make sure that the key is in the action space
                assert (
                    key in self.action_space.spaces.keys()
                ), f"Key {key} is not in the action space"
                for dependency in dependencies:
                    # make sure the dependency is in the action space
                    assert (
                        dependency in self.action_space.spaces.keys()
                    ), f"Dependency {dependency} is not in the action space"
                    # make sure the key is not in the autoregressive dependencies of the dependency. No circular dependencies allowed.
                    assert (
                        key not in autoregressive_dict[dependency]
                    ), f"Key {key} is already in the autoregressive dependencies of {dependency}. Circular dependency detected."

        # check that sample order is valid
        assert set(sample_order) == set(
            self.action_space.spaces.keys()
        ), "sample_order must contain exactly the same elements as action_space keys"
        for i, key in enumerate(sample_order):
            # make sure the key is in the action space
            assert (
                key in self.action_space.spaces.keys()
            ), f"Key {key} is not in the action space"
            if i < len(sample_order) - 1:
                for dependency in autoregressive_dict[key]:
                    # make sure the dependency is not sampled after the key
                    assert (
                        dependency not in sample_order[i + 1 :]
                    ), f"Dependency {dependency} is not sampled before {key}"

        self.autoregressive_dict = autoregressive_dict
        self.sample_order = sample_order

        self.share_features_extractor = share_features_extractor
        self.features_extractor = self.make_features_extractor()
        self.features_dim = self.features_extractor._features_dim
        # print(
        #     f"self.features_extractor._features_dim: {self.features_extractor._features_dim}"
        # )
        # print(f"features_dim: {self.features_dim}")
        if self.share_features_extractor:
            self.pi_features_extractor = self.features_extractor
            self.vf_features_extractor = self.features_extractor
        else:
            self.pi_features_extractor = self.features_extractor
            self.vf_features_extractor = self.make_features_extractor()

        self.log_std_init = log_std_init
        dist_kwargs = None

        assert not (
            squash_output and not use_sde
        ), "squash_output=True is only available when using gSDE (use_sde=True)"
        # Keyword arguments for gSDE distribution
        if use_sde:
            dist_kwargs = {
                "full_std": full_std,
                "squash_output": squash_output,
                "use_expln": use_expln,
                "learn_features": False,
            }

        self.use_sde = use_sde
        self.dist_kwargs = dist_kwargs

        # Action distribution
        self.action_dist = {
            key: make_proba_distribution(
                self.action_space.spaces[key], use_sde=use_sde, dist_kwargs=dist_kwargs
            )
            for key in self.action_space.spaces.keys()
        }
        # for key in self.action_dist.keys():
        #     print(f"action_dist[{key}].action_dim: {self.action_dist[key].action_dim}")

        self._build(lr_schedule)

    def _get_constructor_parameters(self) -> dict[str, Any]:
        data = super()._get_constructor_parameters()

        default_none_kwargs = self.dist_kwargs or collections.defaultdict(lambda: None)  # type: ignore[arg-type, return-value]

        data.update(
            dict(
                net_arch=self.net_arch,
                activation_fn=self.activation_fn,
                use_sde=self.use_sde,
                log_std_init=self.log_std_init,
                squash_output=default_none_kwargs["squash_output"],
                full_std=default_none_kwargs["full_std"],
                use_expln=default_none_kwargs["use_expln"],
                lr_schedule=self._dummy_schedule,  # dummy lr schedule, not needed for loading policy alone
                ortho_init=self.ortho_init,
                optimizer_class=self.optimizer_class,
                optimizer_kwargs=self.optimizer_kwargs,
                features_extractor_class=self.features_extractor_class,
                features_extractor_kwargs=self.features_extractor_kwargs,
            )
        )
        return data

    def reset_noise(self, n_envs: int = 1) -> None:
        """
        Sample new weights for the exploration matrix.

        :param n_envs:
        """
        assert isinstance(
            self.action_dist, StateDependentNoiseDistribution
        ), "reset_noise() is only available when using gSDE"
        self.action_dist.sample_weights(self.log_std, batch_size=n_envs)

    def _build_mlp_extractors(self) -> None:
        """
        Create the policy and value networks.
        Part of the layers can be shared.
        Each mlp extractor has an input that is the concatenation of the feature extractor output and the outputs of the autoregressive dependencies.
        """
        # Note: If net_arch is None and some features extractor is used,
        #       net_arch here is an empty list and mlp_extractor does not
        #       really contain any layers (acts like an identity module).

        # Create ModuleDict for policy MLP extractors
        pi_extractors = {}
        for key in self.sample_order:
            temp_features_dim = self.features_dim
            for dependency in self.autoregressive_dict[key]:
                # print(f"key: {key}, shape: {self.action_space.spaces[key].n}")
                temp_features_dim += self.action_space.spaces[dependency].n

            pi_extractors[f"pi_{key}"] = GeneralisedMlpExtractor(
                temp_features_dim,
                net_arch=self.net_arch["pi"][key],
                activation_fn=self.activation_fn["pi"][key],
                device=self.device,
            )

        # print(f"self.features_dim (vf_extractor): {self.features_dim}")
        self.mlp_extractors = nn.ModuleDict(
            {
                "pi": nn.ModuleDict(pi_extractors),
                "vf": GeneralisedMlpExtractor(
                    self.features_dim,
                    net_arch=self.net_arch["vf"],
                    activation_fn=self.activation_fn["vf"],
                    device=self.device,
                ),
            }
        )

    def _build(self, lr_schedule: Schedule) -> None:
        """
        Create the networks and the optimizer.

        :param lr_schedule: Learning rate schedule
            lr_schedule(1) is the initial learning rate
        """
        self._build_mlp_extractors()

        latent_dim_pi = {
            key: self.mlp_extractors["pi"][f"pi_{key}"].latent_dim
            for key in self.action_space.spaces.keys()
        }

        # Create ModuleDict for action networks
        action_nets = {}
        log_stds = {}

        for key in self.action_space.spaces.keys():
            if isinstance(self.action_dist[key], DiagGaussianDistribution):
                action_nets[f"action_{key}"], log_stds[key] = self.action_dist[
                    key
                ].proba_distribution_net(
                    latent_dim=latent_dim_pi[key], log_std_init=self.log_std_init
                )
            elif isinstance(self.action_dist[key], StateDependentNoiseDistribution):
                action_nets[f"action_{key}"], log_stds[key] = self.action_dist[
                    key
                ].proba_distribution_net(
                    latent_dim=latent_dim_pi[key],
                    latent_sde_dim=latent_dim_pi[key],
                    log_std_init=self.log_std_init,
                )
            elif isinstance(
                self.action_dist[key],
                (
                    CategoricalDistribution,
                    MultiCategoricalDistribution,
                    BernoulliDistribution,
                ),
            ):
                action_nets[f"action_{key}"] = self.action_dist[
                    key
                ].proba_distribution_net(latent_dim=latent_dim_pi[key])
            else:
                raise NotImplementedError(
                    f"Unsupported distribution '{self.action_dist[key]}'."
                )

        self.action_net = nn.ModuleDict(action_nets)
        self.log_std = (
            log_stds  # Keep as regular dict since these are parameters, not modules
        )
        # print(
        #     f"mlp_extractors['vf'].latent_dim: {self.mlp_extractors['vf'].latent_dim}"
        # )
        self.value_net = nn.Linear(self.mlp_extractors["vf"].latent_dim, 1)

        # Init weights: use orthogonal initialization
        # with small initial weight for the output
        if self.ortho_init:
            # TODO: check for features_extractor
            # Values from stable-baselines.
            # features_extractor/mlp values are
            # originally from openai/baselines (default gains/init_scales).
            self.value_net.apply(partial(self.init_weights, gain=1))
            for key in self.action_space.spaces.keys():
                self.action_net[f"action_{key}"].apply(
                    partial(self.init_weights, gain=0.01)
                )
                self.mlp_extractors["pi"][f"pi_{key}"].apply(
                    partial(self.init_weights, gain=np.sqrt(2))
                )
            self.mlp_extractors["vf"].apply(partial(self.init_weights, gain=np.sqrt(2)))

            if not self.share_features_extractor:
                # Note(antonin): this is to keep SB3 results
                # consistent, see GH#1148
                # del module_gains[self.features_extractor]
                # module_gains[self.pi_features_extractor] = np.sqrt(2)
                # module_gains[self.vf_features_extractor] = np.sqrt(2)

                self.pi_features_extractor.apply(
                    partial(self.init_weights, gain=np.sqrt(2))
                )
                self.vf_features_extractor.apply(
                    partial(self.init_weights, gain=np.sqrt(2))
                )

            else:
                self.features_extractor.apply(
                    partial(self.init_weights, gain=np.sqrt(2))
                )

        # Setup optimizer with initial learning rate
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)  # type: ignore[call-arg]

    def forward(
        self, obs: TensorDict, deterministic: bool = False, mask=None
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor]:
        """
        Forward pass in all the networks (actor and critic)

        :param obs: Observation
        :param deterministic: Whether to sample or use deterministic actions
        :return: action, value and log probability of the action
        """
        self.forward_step += 1
        # Preprocess the observation if needed
        features = self.extract_features(obs)
        # print(f"features shape: {features.shape}")

        n_batch = next(iter(obs.values())).shape[0]

        act_dict = {}
        log_prob_dict = {}
        mask_dict = {}

        # print(self.sample_order)

        for key in self.sample_order:
            # build the input for the mlp extractor
            temp_input = [features]
            # get the mask for the current action
            # print(f"mask key: {key}")
            # print(f"type(mask): {type(mask)}")
            temp_mask = (
                [copy.deepcopy(mask[key]) for _ in range(n_batch)]
                if mask is not None
                else None
            )
            # iterate over the autoregressive dependencies
            for dependency in self.autoregressive_dict[key]:
                # get one-hot vector indicating which action was taken for the dependency
                temp_vec = th.zeros(
                    (features.shape[0], self.action_space.spaces[dependency].n),
                    device=self.device,
                )
                # set the one-hot vector to 1 for the action that was taken for the dependency
                idx = th.as_tensor(
                    act_dict[dependency], device=temp_vec.device, dtype=th.long
                )
                # print(f"dependency: {dependency}")
                # print(f"act_dict[dependency]: {act_dict[dependency]}")
                # print(f"idx: {idx}")
                # print(f"idx.shape: {idx.shape}")
                # print(f"temp_vec: {temp_vec}")
                # print(f"temp_vec.shape: {temp_vec.shape}")
                temp_vec.scatter_(1, idx, 1.0)
                # append the one-hot vector to the input
                temp_input.append(temp_vec)
                # print(f"{dependency} shape: {temp_vec.shape}")

                # update the mask for the current action
                # this line will repeatedly index through the mask dictionary
                if temp_mask is not None:
                    for i in range(n_batch):
                        temp_mask[i] = temp_mask[i][act_dict[dependency][i].item()]

            # print(f"temp_mask: {temp_mask}")
            # todo: The mask batching is messed up
            if temp_mask is not None:
                # for i in range(n_batch):
                #     print(f"temp_mask: {temp_mask}")
                #     print(f"temp_mask[i]: {temp_mask[i]}")
                #     print(f"temp_mask[i].shape: {temp_mask[i].shape}")

                mask_dict[key] = np.stack(
                    [t[i] for i, t in enumerate(temp_mask)], axis=0
                )
            else:
                mask_dict[key] = None

            # print(f"temp_input: {temp_input}")
            # print(f"temp_input[shape]: {[i.shape for i in temp_input]}")
            # concatenate the input
            temp_input = th.cat(temp_input, dim=-1)
            # print(f"temp_input shape: {temp_input.shape}")
            # get the latent code for the current action
            # print(f"mlp_extractor key: {key}")
            latent_pi_temp = self.mlp_extractors["pi"][f"pi_{key}"](temp_input)
            # print(f"latent_pi_temp: {latent_pi_temp.shape}")
            # get the action distribution for the current action
            # print(f"act_dict: {act_dict}")
            dist = self._get_action_dist_from_latent(
                latent_pi_temp, key, mask=mask_dict[key]
            )
            # get the action for the current action
            act_dict[key] = dist.get_actions(deterministic=deterministic).unsqueeze(1)
            # get the log probability of the action for the current action
            log_prob_dict[key] = dist.log_prob(np.squeeze(act_dict[key]))

            # print(f"act_dict[{key}]: {act_dict[key]}")

            # with open(self.forward_debug_log, "a") as f:
            #     f.write(f"{self.forward_step},{key},{act_dict[key].item()},{log_prob_dict[key].item()}\n")

        # print(f"log_prob_dict: {log_prob_dict}")
        log_prob = th.sum(th.stack(list(log_prob_dict.values()), dim=0), dim=0)
        # print(f"\ninside of forward (multihead_policy)")
        # self.forward_step += 1
        # print(f"temp_vec: {temp_vec}")
        # print(f"log_prob_dict: {log_prob_dict}")
        # print(f"log_prob: {log_prob}\n")

        # latent_pi = {}
        # for key in self.sample_order:
        #     latent_pi[key] = self.action_net[key](act_dict[key])

        if self.share_features_extractor:
            vf_features = features
        else:
            vf_features = self.vf_features_extractor(features)

        # print(f"vf_features: {vf_features.shape}")
        # print(f"value_net evaluation")
        latent_vf = self.mlp_extractors["vf"](vf_features)
        values = self.value_net(latent_vf)

        return act_dict, values, log_prob, mask_dict

    def extract_features(  # type: ignore[override]
        self,
        obs: PyTorchObs,
        features_extractor: Optional[BaseFeaturesExtractor] = None,
    ) -> Union[th.Tensor, tuple[th.Tensor, th.Tensor]]:
        """
        Preprocess the observation if needed and extract features.

        :param obs: Observation
        :param features_extractor: The features extractor to use. If None, then ``self.features_extractor`` is used.
        :return: The extracted features. If features extractor is not shared, returns a tuple with the
            features for the actor and the features for the critic.
        """
        if self.share_features_extractor:
            return super().extract_features(
                obs,
                (
                    self.features_extractor
                    if features_extractor is None
                    else features_extractor
                ),
            )
        else:
            if features_extractor is not None:
                warnings.warn(
                    "Provided features_extractor will be ignored because the features extractor is not shared.",
                    UserWarning,
                )

            pi_features = super().extract_features(obs, self.pi_features_extractor)
            vf_features = super().extract_features(obs, self.vf_features_extractor)
            return pi_features, vf_features

    def _get_action_dist_from_latent(
        self, latent_pi: th.Tensor, key, mask=None
    ) -> Distribution:
        """
        Retrieve action distribution given the latent codes.

        :param latent_pi: Latent code for the actor
        :param mask: Mask for the action distribution
        :return: Action distribution
        """
        mean_actions = self.action_net[f"action_{key}"](latent_pi)
        if (
            mask is not None  # this is probably not necessary anymore
            and isinstance(self.action_dist[key], CategoricalDistribution)
            and self.mask_env
        ):
            # print(f"mask: {mask}")
            # print(f"mask shape: {mask.shape}")
            # print(f"mean_actions: {mean_actions}")
            # print(f"mean_actions shape: {mean_actions.shape}")
            mean_actions = mean_actions + th.tensor(mask).to(self.device)
            # print(f"new mean_action shape: {mean_actions.shape}")

        if isinstance(self.action_dist[key], DiagGaussianDistribution):
            return self.action_dist[key].proba_distribution(
                mean_actions, self.log_std[key]
            )
        elif isinstance(self.action_dist[key], CategoricalDistribution):
            # Here mean_actions are the logits before the softmax
            return self.action_dist[key].proba_distribution(action_logits=mean_actions)
        elif isinstance(self.action_dist[key], MultiCategoricalDistribution):
            # Here mean_actions are the flattened logits
            return self.action_dist[key].proba_distribution(action_logits=mean_actions)
        elif isinstance(self.action_dist[key], BernoulliDistribution):
            # Here mean_actions are the logits (before rounding to get the binary actions)
            return self.action_dist[key].proba_distribution(action_logits=mean_actions)
        elif isinstance(self.action_dist[key], StateDependentNoiseDistribution):
            # return self.action_dist[key].proba_distribution(
            #     mean_actions, self.log_std, latent_pi
            # )
            raise NotImplementedError("StateDependentNoiseDistribution not implemented")
        else:
            raise ValueError("Invalid action distribution")

    def _predict(
        self,
        observation: PyTorchObs,
        deterministic: bool = False,
        mask: Optional[TensorDict] = None,
    ) -> th.Tensor:
        """
        Get the action according to the policy for a given observation.

        :param observation:
        :param deterministic: Whether to use stochastic or deterministic actions
        :param mask: Mask for the action distribution
        :return: Taken action according to the policy
        """
        features = self.extract_features(observation)

        act_dict = {}
        mask_dict = {}

        for key in self.sample_order:
            # build the input for the mlp extractor
            temp_input = [features]
            # get the mask for the current action
            temp_mask = mask[key] if self.mask_env else None
            # iterate over the autoregressive dependencies
            for dependency in self.autoregressive_dict[key]:
                # get one-hot vector indicating which action was taken for the dependency
                temp_vec = th.zeros(
                    (1, self.action_space.spaces[dependency].n), device=self.device
                )
                # set the one-hot vector to 1 for the action that was taken for the dependency
                temp_vec[0, act_dict[dependency]] = 1.0
                # append the one-hot vector to the input
                temp_input.append(temp_vec)

                # update the mask for the current action
                # this line will repeatedly index through the mask dictionary
                if temp_mask is not None and self.mask_env:
                    temp_mask = temp_mask[act_dict[dependency].item()]

            mask_dict[key] = temp_mask
            # print(f"temp_input: {temp_input}")
            # print(f"temp_input[shape]: {[i.shape for i in temp_input]}")
            # concatenate the input
            temp_input = th.cat(temp_input, dim=-1)
            # get the latent code for the current action
            # print(f"mlp_extractor key: {key}")
            latent_pi_temp = self.mlp_extractors["pi"][f"pi_{key}"](temp_input)
            # get the action distribution for the current action
            # print(f"act_dict: {act_dict}")
            dist = self._get_action_dist_from_latent(
                latent_pi_temp, key, mask=temp_mask
            )
            # get the action for the current action
            act_dict[key] = dist.get_actions(deterministic=True)

        return act_dict

    def evaluate_actions(
        self, obs: PyTorchObs, actions: TensorDict, masks: TensorDict
    ) -> tuple[th.Tensor, th.Tensor, Optional[th.Tensor]]:
        """
        Evaluate actions according to the current policy,
        given the observations.

        :param obs: Observation
        :param actions: Actions
        :return: estimated value, log likelihood of taking those actions
            and entropy of the action distribution.
        """
        self.evaluate_actions_step += 1
        # Preprocess the observation if needed
        features = self.extract_features(obs)

        log_prob_dict = {}
        entropy_dict = {}

        # print(f"actions: {actions}")

        for key in self.sample_order:
            a = actions[key]

            # build the input for the mlp extractor
            temp_input = [features]
            temp_mask = masks[key]
            # iterate over the autoregressive dependencies
            for dependency in self.autoregressive_dict[key]:
                # get one-hot vector indicating which action was taken for the dependency
                one_hot_vec = F.one_hot(
                    actions[dependency],
                    num_classes=self.action_space.spaces[dependency].n,
                )
                # append the one-hot vector to the input
                temp_input.append(one_hot_vec)

            # concatenate the input
            temp_input = th.cat(temp_input, dim=-1)
            # get the latent code for the current action
            latent_pi_temp = self.mlp_extractors["pi"][f"pi_{key}"](temp_input)
            # get the action distribution for the current action
            dist = self._get_action_dist_from_latent(
                latent_pi_temp, key, mask=temp_mask
            )
            # get the log probability of the action for the current action
            log_prob_dict[key] = dist.log_prob(actions[key])
            entropy_dict[key] = dist.entropy()
            # print(f"dist: {dist}")
            # print(f"entropy_dict: {entropy_dict}")
            # print(f"log_prob_dict: {log_prob_dict}")
            # print(f"obs: {obs}")

            # with open(self.evaluate_actions_debug_log, "a") as f:
            #     for i in range(obs['obs'].shape[0]):
            #         print(f"actions[key][i]: {actions[key][i]}")
            #         print(f"log_prob_dict[key][i]: {log_prob_dict[key][i]}")
            #         print(f"entropy_dict[key][i]: {entropy_dict[key][i]}")
            #         print(f"obs['obs']: {obs['obs']}")
            #         print(f"obs['obs'].shape: {obs['obs'].shape}")
            #         # print(f"obs['obs'][0, i, 0]: {obs['obs'][i, i, 0]}")
            #         # print(f"obs['obs'][0, i, 1]: {obs['obs'][0, i, 1]}")
            #         # print(f"obs['obs'][0, i, 2]: {obs['obs'][0, i, 2]}")
            #         # print(f"obs['obs'][0, i, 3]: {obs['obs'][0, i, 3]}")
            #         print(f"self.evaluate_actions_step: {self.evaluate_actions_step}")
            #         print(f"key: {key}")

            #         f.write(
            #             f"{self.evaluate_actions_step},{key},{obs['obs'][i, 0, 0]},{obs['obs'][i, 0, 1]},{obs['obs'][i, 0, 2]},{obs['obs'][i, 0, 3]},{actions[key][i]},{log_prob_dict[key][i]},{entropy_dict[key][i]}\n"
            #             )

        log_prob = th.sum(th.stack(list(log_prob_dict.values()), dim=0), dim=0)
        if self.share_features_extractor:
            vf_features = features
        else:
            vf_features = self.vf_features_extractor(features)

        # print(f"vf_features: {vf_features.shape}")
        # print(f"value_net evaluation")
        latent_vf = self.mlp_extractors["vf"](vf_features)
        values = self.value_net(latent_vf)
        entropy = th.sum(th.stack(list(entropy_dict.values()), dim=0), dim=0)
        # print(f"\ninside of evaluate_actions (multihead_policy)")
        # print(f"actions: {actions}")
        # print(f"log_prob_dict: {log_prob_dict}")
        # print(f"log_prob: {log_prob}")
        # print(f"entropy_dict: {entropy_dict}")
        # print(f"entropy: {entropy}\n")
        return values, log_prob, entropy

    def predict_values(self, obs: PyTorchObs) -> th.Tensor:
        """
        Get the estimated values according to the current policy given the observations.

        :param obs: Observation
        :return: the estimated values.
        """
        features = super().extract_features(obs, self.vf_features_extractor)
        # print(f"features: {features}")
        latent_vf = self.mlp_extractors["vf"](features)
        return self.value_net(latent_vf)

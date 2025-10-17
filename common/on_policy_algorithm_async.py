import sys
import time
import warnings
from typing import Any, Optional, TypeVar, Union

import numpy as np
import torch as th
from gymnasium import spaces
import time
import copy

from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.buffers import (
    DictRolloutBuffer,
    RolloutBuffer,
    AsyncRolloutBuffer,
)
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.type_aliases import GymEnv, MaybeCallback, Schedule
from stable_baselines3.common.utils import obs_as_tensor, safe_mean
from stable_baselines3.common.vec_env import VecEnv

SelfAsyncOnPolicyAlgorithm = TypeVar(
    "SelfAsyncOnPolicyAlgorithm", bound="AsyncOnPolicyAlgorithm"
)


class AsyncOnPolicyAlgorithm(BaseAlgorithm):
    """
    The base for On-Policy algorithms (ex: A2C/PPO).

    :param policy: The policy model to use (MlpPolicy, CnnPolicy, ...)
    :param env: The environment to learn from (if registered in Gym, can be str)
    :param learning_rate: The learning rate, it can be a function
        of the current progress remaining (from 1 to 0)
    :param n_steps: The number of steps to run for each environment per update
        (i.e. batch size is n_steps * n_env where n_env is number of environment copies running in parallel)
    :param gamma: Discount factor
    :param gae_lambda: Factor for trade-off of bias vs variance for Generalized Advantage Estimator.
        Equivalent to classic advantage when set to 1.
    :param ent_coef: Entropy coefficient for the loss calculation
    :param vf_coef: Value function coefficient for the loss calculation
    :param max_grad_norm: The maximum value for the gradient clipping
    :param use_sde: Whether to use generalized State Dependent Exploration (gSDE)
        instead of action noise exploration (default: False)
    :param sde_sample_freq: Sample a new noise matrix every n steps when using gSDE
        Default: -1 (only sample at the beginning of the rollout)
    :param rollout_buffer_class: Rollout buffer class to use. If ``None``, it will be automatically selected.
    :param rollout_buffer_kwargs: Keyword arguments to pass to the rollout buffer on creation.
    :param stats_window_size: Window size for the rollout logging, specifying the number of episodes to average
        the reported success rate, mean episode length, and mean reward over
    :param tensorboard_log: the log location for tensorboard (if None, no logging)
    :param monitor_wrapper: When creating an environment, whether to wrap it
        or not in a Monitor wrapper.
    :param policy_kwargs: additional arguments to be passed to the policy on creation
    :param verbose: Verbosity level: 0 for no output, 1 for info messages (such as device or wrappers used), 2 for
        debug messages
    :param seed: Seed for the pseudo random generators
    :param device: Device (cpu, cuda, ...) on which the code should be run.
        Setting it to auto, the code will be run on the GPU if possible.
    :param _init_setup_model: Whether or not to build the network at the creation of the instance
    :param supported_action_spaces: The action spaces supported by the algorithm.
    """

    async_rollout_buffer: AsyncRolloutBuffer
    policy: ActorCriticPolicy

    def __init__(
        self,
        policy: Union[str, type[ActorCriticPolicy]],
        env: Union[GymEnv, str],
        learning_rate: Union[float, Schedule],
        n_steps: int,
        gamma: float,
        gae_lambda: float,
        ent_coef: float,
        vf_coef: float,
        max_grad_norm: float,
        use_sde: bool,
        sde_sample_freq: int,
        rollout_buffer_class: Optional[type[AsyncRolloutBuffer]] = None,
        rollout_buffer_kwargs: Optional[dict[str, Any]] = None,
        stats_window_size: int = 100,
        tensorboard_log: Optional[str] = None,
        monitor_wrapper: bool = True,
        policy_kwargs: Optional[dict[str, Any]] = None,
        verbose: int = 0,
        seed: Optional[int] = None,
        device: Union[th.device, str] = "auto",
        _init_setup_model: bool = True,
        supported_action_spaces: Optional[tuple[type[spaces.Space], ...]] = None,
    ):
        super().__init__(
            policy=policy,
            env=env,
            learning_rate=learning_rate,
            policy_kwargs=policy_kwargs,
            verbose=verbose,
            device=device,
            use_sde=use_sde,
            sde_sample_freq=sde_sample_freq,
            support_multi_env=True,
            monitor_wrapper=monitor_wrapper,
            seed=seed,
            stats_window_size=stats_window_size,
            tensorboard_log=tensorboard_log,
            supported_action_spaces=supported_action_spaces,
        )

        self.n_steps = n_steps
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.rollout_buffer_class = rollout_buffer_class
        self.rollout_buffer_kwargs = rollout_buffer_kwargs or {}

        self.dones = np.array([False for _ in range(self.n_envs)])
        self.infos = [{} for _ in range(self.n_envs)]
        self.values = np.zeros((self.n_envs,))
        self.log_probs = np.zeros((self.n_envs,))
        self.actions = (
            np.zeros(self.n_envs)
            if len(self.action_space.shape) == 0
            else np.zeros((self.n_envs, self.action_space.shape[0]))
        )
        self.actions = (
            self.actions.astype(np.int64)
            if isinstance(self.action_space, spaces.Discrete)
            else self.actions
        )
        self.rewards = np.zeros((self.n_envs,))
        self.new_obs = copy.deepcopy(self._last_obs)

        if _init_setup_model:
            self._setup_model()

    def _setup_model(self) -> None:
        self._setup_lr_schedule()
        self.set_random_seed(self.seed)

        if self.rollout_buffer_class is None:
            if isinstance(self.observation_space, spaces.Dict):
                self.rollout_buffer_class = DictRolloutBuffer
            else:
                self.rollout_buffer_class = AsyncRolloutBuffer

        self.rollout_buffer = self.rollout_buffer_class(
            self.n_steps * self.env.num_envs,
            self.observation_space,  # type: ignore[arg-type]
            self.action_space,
            device=self.device,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            n_envs=self.n_envs,
            **self.rollout_buffer_kwargs,
        )
        self.policy = self.policy_class(  # type: ignore[assignment]
            self.observation_space,
            self.action_space,
            self.lr_schedule,
            use_sde=self.use_sde,
            **self.policy_kwargs,
        )
        self.policy = self.policy.to(self.device)
        # Warn when not using CPU with MlpPolicy
        self._maybe_recommend_cpu()

    def _maybe_recommend_cpu(self, mlp_class_name: str = "ActorCriticPolicy") -> None:
        """
        Recommend to use CPU only when using A2C/PPO with MlpPolicy.

        :param: The name of the class for the default MlpPolicy.
        """
        policy_class_name = self.policy_class.__name__
        if self.device != th.device("cpu") and policy_class_name == mlp_class_name:
            warnings.warn(
                f"You are trying to run {self.__class__.__name__} on the GPU, "
                "but it is primarily intended to run on the CPU when not using a CNN policy "
                f"(you are using {policy_class_name} which should be a MlpPolicy). "
                "See https://github.com/DLR-RM/stable-baselines3/issues/1245 "
                "for more info. "
                "You can pass `device='cpu'` or `export CUDA_VISIBLE_DEVICES=` to force using the CPU."
                "Note: The model will train, but the GPU utilization will be poor and "
                "the training might take longer than on CPU.",
                UserWarning,
            )

    def collect_rollouts(
        self,
        env: VecEnv,
        callback: BaseCallback,
        rollout_buffer: AsyncRolloutBuffer,
        n_rollout_steps: int,
    ) -> bool:
        """
        Collect experiences using the current policy and fill a ``RolloutBuffer``.
        The term rollout here refers to the model-free notion and should not
        be used with the concept of rollout used in model-based RL or planning.

        :param env: The training environment
        :param callback: Callback that will be called at each step
            (and at the beginning and end of the rollout)
        :param rollout_buffer: Buffer to fill with rollouts
        :param n_rollout_steps: Number of experiences to collect per environment
        :return: True if function returned with at least `n_rollout_steps`
            collected, False if callback terminated rollout prematurely.
        """
        assert self._last_obs is not None, "No previous observation was provided"

        # print("self._last_obs.shape: ", self._last_obs.shape)
        # print("self._last_obs[0]: ", self._last_obs[0])

        # Switch to eval mode (this affects batch norm / dropout)
        self.policy.set_training_mode(False)

        n_steps_begun = 0
        n_steps_finished = 0
        rollout_buffer.reset()
        # Sample new weights for the state dependent exploration
        if self.use_sde:
            self.policy.reset_noise(env.num_envs)

        callback.on_rollout_start()

        env_counter = 0
        # note: we want to start a new step if a process is not running a step and
        # note: we have more steps to run
        running = [False for _ in range(env.num_envs)]
        # rewards = np.zeros((env.num_envs,))
        # actions = (
        #     np.zeros(env.num_envs)
        #     if len(self.action_space.shape) == 0
        #     else np.zeros((env.num_envs, self.action_space.shape[0]))
        # )
        # actions = (
        #     actions.astype(np.int64)
        #     if isinstance(self.action_space, spaces.Discrete)
        #     else actions
        # )
        # print("self.action_space.shape: ", self.action_space.shape)
        # print("type(self.action_space.shape): ", type(self.action_space.shape))
        # print("actions.shape: ", actions.shape)
        new_obs = copy.deepcopy(self._last_obs)

        while n_steps_finished < n_rollout_steps or any(running):
            # print("Rolling out")

            # poll the remote to see if we have received an output from a step
            step_finished = env.remotes[env_counter].poll()
            # print("Step finished: ", step_finished)

            if step_finished and self.values[env_counter] == 0:
                print("self.values[env_counter]: ", self.values[env_counter])
                # (
                #     new_obs[env_counter],
                #     rewards[env_counter],
                #     dones[env_counter],
                #     infos[env_counter],
                #     env.reset_infos[env_counter],
                # ) = env.remotes[env_counter].recv()
                # print("n_steps: ", env.reset_infos[env_counter]["n_steps"])
                # print("env_step: ", env.n_steps)
                print("step_finished: ", step_finished)
                print("remote: ", env.remotes[env_counter].recv())
                print("STOPPPP")
                time.sleep(100)

            # check if the step is finished
            if step_finished:
                # print(f"Step finished: {n_steps_finished}/{n_rollout_steps}")

                # get the output from the step
                (
                    new_obs[env_counter],
                    self.rewards[env_counter],
                    self.dones[env_counter],
                    self.infos[env_counter],
                    env.reset_infos[env_counter],
                ) = env.remotes[env_counter].recv()

                running[env_counter] = False
                self.num_timesteps += 1
                n_steps_finished += 1

                # Give access to local variables
                callback.update_locals(locals())
                if not callback.on_step():
                    return False

                # print("infos[env_counter]: ", infos[env_counter : env_counter + 1])
                # print("dones[env_counter]: ", dones[env_counter : env_counter + 1])
                self._update_info_buffer(
                    self.infos[env_counter : env_counter + 1],
                    self.dones[env_counter : env_counter + 1],
                )

                # Handle timeout by bootstrapping with value function
                # see GitHub issue #633
                if (
                    self.dones[env_counter]
                    and self.infos[env_counter].get("terminal_observation") is not None
                    and self.infos[env_counter].get("TimeLimit.truncated", False)
                ):
                    terminal_obs = self.policy.obs_to_tensor(
                        self.infos[env_counter]["terminal_observation"]
                    )[0]
                    with th.no_grad():
                        terminal_value = self.policy.predict_values(terminal_obs)[0]  # type: ignore[arg-type]
                    self.rewards[env_counter] += self.gamma * terminal_value

                # if self.values[env_counter] == 0:
                #     print("self.values[env_counter]: ", self.values[env_counter])
                #     print("STOPPPP")
                #     time.sleep(100)

                if self.values[env_counter] == 0:
                    print("self.values[env_counter]: ", self.values[env_counter])
                    print("STOPPPP. Problem before adding to buffer")
                    time.sleep(100)

                rollout_buffer.add(
                    self._last_obs[env_counter],  # type: ignore[arg-type]
                    self.actions[env_counter],
                    self.rewards[env_counter],
                    self._last_episode_starts[env_counter],  # type: ignore[arg-type]
                    self.values[env_counter],
                    self.log_probs[env_counter],
                    env_counter,
                )
                self._last_obs[env_counter] = new_obs[env_counter]  # type: ignore[assignment]
                self._last_episode_starts[env_counter] = self.dones[env_counter]

            # Check if this environment should take a new step
            take_new_step = (
                not running[env_counter] and n_steps_begun <= n_rollout_steps
            )

            if take_new_step:
                # print(f"take_new_step: {n_steps_begun}/{n_rollout_steps}")
                # update the running flag
                running[env_counter] = True
                if (
                    self.use_sde
                    and self.sde_sample_freq > 0
                    and n_steps_begun % self.sde_sample_freq == 0
                ):
                    # Sample a new noise matrix
                    self.policy.reset_noise(env.num_envs)

                with th.no_grad():
                    # Convert to pytorch tensor or to TensorDict
                    # print("self._last_obs: ", self._last_obs)
                    # print("self._last_obs[env_counter]: ", self._last_obs[env_counter])
                    obs_tensor = obs_as_tensor(
                        self._last_obs[env_counter], self.device
                    ).view(1, -1)
                    # print("obs_tensor: ", obs_tensor)
                    (
                        self.actions[env_counter],
                        self.values[env_counter],
                        self.log_probs[env_counter],
                    ) = self.policy(obs_tensor)
                    # print("actions[env_counter]: ", actions[env_counter])
                    # print("values[env_counter]: ", values[env_counter])
                    # print("log_probs[env_counter]: ", log_probs[env_counter])
                # actions[env_counter] = actions[env_counter].cpu().numpy()

                # Rescale and perform action
                clipped_action = self.actions[env_counter]

                if isinstance(self.action_space, spaces.Box):
                    if self.policy.squash_output:
                        # Unscale the actions to match env bounds
                        # if they were previously squashed (scaled in [-1, 1])
                        clipped_action = self.policy.unscale_action(clipped_action)
                    else:
                        # Otherwise, clip the actions to avoid out of bound error
                        # as we are sampling from an unbounded Gaussian distribution
                        clipped_action = np.clip(
                            self.actions[env_counter],
                            self.action_space.low,
                            self.action_space.high,
                        )

                # take a new step with this environment
                env.step_async(clipped_action, env_counter)
                # print("The step has been taken")
                # print("env_counter: ", env_counter)
                # time.sleep(2)

                n_steps_begun += 1

            env_counter = (env_counter + 1) % env.num_envs

        with th.no_grad():
            # Compute value for the last timestep
            values = self.policy.predict_values(obs_as_tensor(new_obs, self.device))  # type: ignore[arg-type]

        self.rollout_buffer.compute_returns_and_advantage(
            last_values=values, dones=self.dones
        )

        callback.update_locals(locals())

        callback.on_rollout_end()

        pause = False
        for i in range(self.n_envs):

            if env.remotes[i].poll():
                print("timesteps: ", self.num_timesteps)
                print("Problem with remote: ", i)
                pause = True
        if pause:
            time.sleep(100)

        return True

    def train(self) -> None:
        """
        Consume current rollout data and update policy parameters.
        Implemented by individual algorithms.
        """
        raise NotImplementedError

    def _dump_logs(self, iteration: int) -> None:
        """
        Write log.

        :param iteration: Current logging iteration
        """
        assert self.ep_info_buffer is not None
        assert self.ep_success_buffer is not None

        time_elapsed = max(
            (time.time_ns() - self.start_time) / 1e9, sys.float_info.epsilon
        )
        fps = int((self.num_timesteps - self._num_timesteps_at_start) / time_elapsed)
        self.logger.record("time/iterations", iteration, exclude="tensorboard")
        if len(self.ep_info_buffer) > 0 and len(self.ep_info_buffer[0]) > 0:
            self.logger.record(
                "rollout/ep_rew_mean",
                safe_mean([ep_info["r"] for ep_info in self.ep_info_buffer]),
            )
            self.logger.record(
                "rollout/ep_len_mean",
                safe_mean([ep_info["l"] for ep_info in self.ep_info_buffer]),
            )
        self.logger.record("time/fps", fps)
        self.logger.record(
            "time/time_elapsed", int(time_elapsed), exclude="tensorboard"
        )
        self.logger.record(
            "time/total_timesteps", self.num_timesteps, exclude="tensorboard"
        )
        if len(self.ep_success_buffer) > 0:
            self.logger.record(
                "rollout/success_rate", safe_mean(self.ep_success_buffer)
            )
        self.logger.dump(step=self.num_timesteps)

    def learn(
        self: SelfAsyncOnPolicyAlgorithm,
        total_timesteps: int,
        callback: MaybeCallback = None,
        log_interval: int = 1,
        tb_log_name: str = "OnPolicyAlgorithm",
        reset_num_timesteps: bool = True,
        progress_bar: bool = False,
    ) -> SelfAsyncOnPolicyAlgorithm:
        iteration = 0

        total_timesteps, callback = self._setup_learn(
            total_timesteps,
            callback,
            reset_num_timesteps,
            tb_log_name,
            progress_bar,
        )

        callback.on_training_start(locals(), globals())

        assert self.env is not None

        while self.num_timesteps < total_timesteps:
            print("starting rollout")
            print(f"self.num_timesteps beginning rollout: {self.num_timesteps}")
            t = time.time()
            continue_training = self.collect_rollouts(
                self.env,
                callback,
                self.rollout_buffer,
                n_rollout_steps=self.n_steps * self.env.num_envs,
            )
            print(f"rollout finished in {time.time() - t} seconds")
            print(f"self.num_timesteps after rollout: {self.num_timesteps}")
            with open("buffer.txt", "a") as f:
                f.write(f"\n\ntimesteps: {self.num_timesteps}")
                f.write("\nobservations: ")
                f.write(f"{self.rollout_buffer.observations[0:10]}")
                f.write("\nactions: ")
                f.write(f"{self.rollout_buffer.actions[0:10]}")
                f.write("\nrewards: ")
                f.write(f"{self.rollout_buffer.rewards[0:10]}")
                f.write("\nvalues: ")
                f.write(f"{self.rollout_buffer.values[0:10]}")
                f.write("\nlog_probs: ")
                f.write(f"{self.rollout_buffer.log_probs[0:10]}")
            if not continue_training:
                break

            iteration += 1
            self._update_current_progress_remaining(self.num_timesteps, total_timesteps)

            # Display training infos
            if log_interval is not None and iteration % log_interval == 0:
                assert self.ep_info_buffer is not None
                self._dump_logs(iteration)

            self.train()

        callback.on_training_end()

        return self

    def _get_torch_save_params(self) -> tuple[list[str], list[str]]:
        state_dicts = ["policy", "policy.optimizer"]

        return state_dicts, []

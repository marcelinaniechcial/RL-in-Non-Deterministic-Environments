from enum import Enum
import gymnasium as gym
from gymnasium import spaces
import pygame
import numpy as np
from random import randint

#
AGENT_SPRITE_PIXEL_SIZE = 48


class Spritesheet:
    def __init__(self, filename):
        try:
            self.sheet = pygame.image.load(filename).convert()
        except pygame.error as message:
            print("Unable to load spritesheet image:", filename)
            raise SystemExit(message)

    # Load a specific image from a specific rectangle
    def image_at(self, rectangle, colorkey=None):
        "Loads image from x,y,x+offset,y+offset"
        rect = pygame.Rect(rectangle)
        image = pygame.Surface(rect.size).convert()
        image.blit(self.sheet, (0, 0), rect)
        if colorkey is not None:
            if colorkey == -1:
                colorkey = image.get_at((0, 0))
            image.set_colorkey(colorkey, pygame.RLEACCEL)
        return image

    # Load a whole bunch of images and return them as a list
    def images_at(self, rects, colorkey=None):
        "Loads multiple images, supply a list of coordinates"
        return [self.image_at(rect, colorkey) for rect in rects]

    # Load a whole strip of images
    def load_strip(self, rect, image_count, colorkey=None):
        "Loads a strip of images and returns them as a list"
        tups = [
            (rect[0] + rect[2] * x, rect[1], rect[2], rect[3])
            for x in range(image_count)
        ]
        return self.images_at(tups, colorkey)


# Obstacle Location Constants
BLUE_CAR = np.array([2, 1])
GREEN_CAR = np.array([3, 2])
SECOND_BLUE_CAR = np.array([4, 4])
SECOND_GREEN_CAR = np.array([0, 4])
OBSTACLE_LOCATIONS = [BLUE_CAR, GREEN_CAR, SECOND_BLUE_CAR, SECOND_GREEN_CAR]


class Actions(Enum):
    right = 0
    up = 1
    left = 2
    down = 3
    pickup = 4
    drop = 5


class ObservationKeys(Enum):
    AGENT = "agent"
    PICK_UP_TARGET = "pick_up_target"
    TARGET = "target"


class InfoKeys(Enum):
    HOUSE_DISTANCE = "distance"
    PICKUP_DISTANCE = "pickup-distance"
    TRANSITION_PROBABILITIES = "transition_probabilities"


class RewardKeys(Enum):
    HouseAndTarget = "house-and-target"
    HouseNotTarget = "house-not-target"
    OnlyTarget = "only-target"
    OtherMove = "other-move"
    CarHit = "car-hit"


class GridWorldEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}
    rewards = {}
    def __init__(self, render_mode=None, size=5, is_stochastic=False, reward_structure=None):
        keys = [k.value for k in RewardKeys]
        if reward_structure is None:
            for item in list(zip(keys, [2, -1, 1, 0, -30])):
                self.rewards.update({item[0]: item[1]})
        else:
            for item in list(zip(keys, reward_structure)):
                self.rewards.update({item[0]: item[1]})

        self.size = size  # The size of the square grid
        self.is_stochastic = is_stochastic
        self.window_size = 512  # The size of the PyGame window
        self._current_action = None
        # A dictionary with the spritesheets of the cars
        self.car_spritesheets = {}
        # Choose correct image depending on direction of agent
        self.action_to_agent_spritesheet_location = {}.fromkeys(
            [*Actions],
        )
        self.action_to_agent_spritesheet_location = {
            key.value: (
                0,
                key.value * AGENT_SPRITE_PIXEL_SIZE,
                AGENT_SPRITE_PIXEL_SIZE,
                AGENT_SPRITE_PIXEL_SIZE,
            )
            for key, values in self.action_to_agent_spritesheet_location.items()
        }

        # Observations are dictionaries with the agent's and the target's location.
        # Each location is encoded as an element of {0, ..., `size`}^2,
        # i.e. MultiDiscrete([size, size]).
        self.observation_space = spaces.Dict(
            {
                ObservationKeys.AGENT: spaces.Box(0, size - 1, shape=(2,), dtype=int),
                ObservationKeys.PICK_UP_TARGET: spaces.Box(
                    0, size - 1, shape=(2,), dtype=int
                ),
                ObservationKeys.TARGET: spaces.Box(0, size - 1, shape=(2,), dtype=int),
            }
        )

        # We have len(Actions) actions TODO: Enable once we don't use the random policy OR detect random policy
        # self.action_space = spaces.Discrete(len(Actions))
        self.action_space = spaces.Discrete(4)

        """
        The following dictionary maps abstract actions from `self.action_space` to 
        the direction we will walk in if that action is taken.
        i.e. 0 corresponds to "right", 1 to "up" etc.
        """
        self._action_to_direction = {
            Actions.right.value: np.array([1, 0]),
            Actions.up.value: np.array([0, 1]),
            Actions.left.value: np.array([-1, 0]),
            Actions.down.value: np.array([0, -1]),
        }

        self._full_actions = {
            Actions.pickup.value: np.array([0, 0]),
            Actions.drop.value: np.array([0, 0]),
        }.update(self._action_to_direction)

        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode

        """
        If human-rendering is used, `self.window` will be a reference
        to the window that we draw to. `self.clock` will be a clock that is used
        to ensure that the environment is rendered at the correct framerate in
        human-mode. They will remain `None` until human-mode is used for the
        first time.
        """
        self.window = None
        self.clock = None

        self.has_reached_pickup_target = False
        # location when the env is reset
        self.location = [0,0]

    def get_size(self):
        return self.size

    def get_action_space_size(self):
        return self.action_space.n

    def _get_obs(self):
        return {
            ObservationKeys.AGENT: self._agent_location,
            ObservationKeys.PICK_UP_TARGET: self._pick_up_location,
            ObservationKeys.TARGET: self._target_location,
        }

    def _get_info(self):
        return {
            InfoKeys.HOUSE_DISTANCE: np.linalg.norm(
                self._agent_location - self._target_location, ord=1
            ),
            InfoKeys.PICKUP_DISTANCE: np.linalg.norm(
                self._agent_location - self._pick_up_location, ord=1
            ),
            # Initialize
            InfoKeys.TRANSITION_PROBABILITIES: []
        }

    def set_location(self, location=[0,0]):
        self.location = location

    def reset(self, seed=None, options=None):
        # We need the following line to seed self.np_random
        super().reset(seed=seed)
        # Reset with a random action which is a movement
        self._current_action = randint(0, 4)
        # Choose the agent's location uniformly at random
        # self._agent_location = self.np_random.integers(0, self.size, size=2, dtype=int)
        self._agent_location = np.array(self.location)

        self._pick_up_location = np.array([4, 2])

        # We will sample the target's location randomly until it does not
        # coincide with the agent's location
        self._target_location = np.array([2, 3])
        # while np.array_equal(self._target_location, self._agent_location):
        #     self._target_location = self.np_random.integers(
        #         0, self.size, size=2, dtype=int
        #     )
        self.has_reached_pickup_target = False
        observation = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self._render_frame()

        return observation, info

    def get_transition_probabilities(self, state, action):
        # Defining the transition probabilities - we move in the intended direction with
        # 70% certainty but in the other 30% the car makes random turns
        transition_probability = {
            "intended_direction": 0.7,
            'left': 0.15,
            'right': 0.15,
        }
        possible_next_states = []
        intended_direction = self._action_to_direction[action]
        left_direction = np.array([-intended_direction[1], intended_direction[0]])
        right_direction = np.array([intended_direction[1], -intended_direction[0]])

        for outcome, prob in transition_probability.items():

            if outcome == "intended_direction":
                direction = intended_direction
            elif outcome == "left":
                direction = left_direction
            elif outcome == "right":
                direction = right_direction

            next_state = np.clip(np.array(state) + direction, 0, self.size - 1)

            possible_next_states.append((tuple(next_state), prob))

        return possible_next_states

    def step(self, action):
        # # Map the action (element of {0,1,2,3}) to the direction we walk in

        direction = self._action_to_direction[action]
        self._current_action = action

        if not self.is_stochastic:
            # We use `np.clip` to make sure we don't leave the grid
            self._agent_location = np.clip(
                self._agent_location + direction, 0, self.size - 1
            )
        else:
            # Get current state
            state = tuple(self._agent_location)

            # Get transition probabilities for this action
            possible_transitions = self.get_transition_probabilities(state, action)

            # Sample the next state based on transition probabilities
            next_state_choices, probabilities = zip(*possible_transitions)
            chosen_next_state = next_state_choices[np.random.choice(len(next_state_choices), p=probabilities)]

            # Update agent's position
            self._agent_location = np.array(chosen_next_state)

        # TODO: Optimize:
        if not self.has_reached_pickup_target:
            self.has_reached_pickup_target = np.array_equal(
                self._agent_location, self._pick_up_location
            )

        # An episode is done iff the agent has reached the target
        # terminal state
        has_reached_house = np.array_equal(self._agent_location, self._target_location)
        terminated = self.has_reached_pickup_target and has_reached_house

        if has_reached_house and self.has_reached_pickup_target:
            reward = self.rewards[RewardKeys.HouseAndTarget.value]
        elif has_reached_house and not self.has_reached_pickup_target:
            reward = self.rewards[RewardKeys.HouseNotTarget.value]
        elif self.has_reached_pickup_target:
            reward = self.rewards[RewardKeys.OnlyTarget.value]  # Binary sparse rewards
        else:
            reward = self.rewards[RewardKeys.OtherMove.value]

        # Check if we've hit a car
        for obstacle_location in OBSTACLE_LOCATIONS:
            if np.array_equal(obstacle_location, self._agent_location):
                reward = self.rewards[RewardKeys.CarHit.value]

        observation = self._get_obs()
        info = self._get_info()

        if self.is_stochastic:
            info.update({
                InfoKeys.TRANSITION_PROBABILITIES: self.get_transition_probabilities(state, action)
            })

        if self.render_mode == "human":
            self._render_frame()

        return observation, reward, terminated, False, info

    def render(self):
        if self.render_mode == "rgb_array":
            return self._render_frame()

    def tile_surface(self, surface, image):
        tile_width, tile_height = image.get_size()

        for x in range(0, surface.get_width(), tile_width):
            for y in range(0, surface.get_height(), tile_height):
                surface.blit(image, (x, y))

    def __render_car(self, orientation, location, car_type, pix_square_size, canvas):
        """
        Helper function which draws the cars
        :param orientation: orientantion corresponding to the image
        :param location: location on map
        :param car_type: car to draw based on image name
        :param pix_square_size: size of square to be drawn
        :param canvas: main canvas to draw on
        :return:
        """
        image = self.car_spritesheets[car_type].image_at(
            self.action_to_agent_spritesheet_location[orientation],
            colorkey=(0, 0, 0),  # Black is not blitted in pygame
        )
        # Makes sure the car is bigger
        image = pygame.transform.scale(
            image, (pix_square_size, pix_square_size)
        )
        canvas.blit(image.convert(), location * pix_square_size)

    def _render_frame(self):
        if self.window is None and self.render_mode == "human":
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode((self.window_size, self.window_size))
        if self.clock is None and self.render_mode == "human":
            self.clock = pygame.time.Clock()

        tile_image = pygame.image.load("gymnasium_env/resources/gravel.png")

        # Load all car images at once and put their spritesheet objects in a dictionary
        # where the image filename + "_spritesheet" is its key
        for car_img in ['car', 'green_car', 'blue_car']:
            self.car_spritesheets.update(
                {car_img + '_spritesheet': Spritesheet(f"gymnasium_env/resources/{car_img}.png")})

        canvas = pygame.Surface((self.window_size, self.window_size))
        self.tile_surface(canvas, tile_image)

        pix_square_size = (
                self.window_size / self.size
        )  # The size of a single grid square in pixels

        target_house_image = pygame.image.load("gymnasium_env/resources/kashturka.png")
        target_house_image = pygame.transform.scale(
            target_house_image, (pix_square_size, pix_square_size)
        )
        canvas.blit(
            target_house_image.convert_alpha(), pix_square_size * self._target_location
        )

        if not self.has_reached_pickup_target:
            target_human_image = pygame.image.load(
                "gymnasium_env/resources/chovechka.png"
            )
            # scale up to grid square size
            target_human_image = pygame.transform.scale(
                target_human_image, (AGENT_SPRITE_PIXEL_SIZE, AGENT_SPRITE_PIXEL_SIZE)
            )
            canvas.blit(
                target_human_image.convert_alpha(),
                pix_square_size * self._pick_up_location,
            )

        # Now we draw the agent
        # Our agent is the red car
        self.__render_car(self._current_action, self._agent_location, "car_spritesheet", pix_square_size, canvas)

        self.__render_car(Actions.left.value,
                          BLUE_CAR,
                          "blue_car_spritesheet",
                          pix_square_size,
                          canvas)

        self.__render_car(Actions.right.value,
                          GREEN_CAR,
                          "green_car_spritesheet",
                          pix_square_size,
                          canvas)

        self.__render_car(Actions.left.value,
                          SECOND_BLUE_CAR,
                          "blue_car_spritesheet",
                          pix_square_size,
                          canvas)

        self.__render_car(Actions.up.value,
                          SECOND_GREEN_CAR,
                          "green_car_spritesheet",
                          pix_square_size,
                          canvas)

        # Finally, add some gridlines
        # for x in range(self.size + 1):
        #     pygame.draw.line(
        #         canvas,
        #         0,
        #         (0, pix_square_size * x),
        #         (self.window_size, pix_square_size * x),
        #         width=3,
        #     )
        #     pygame.draw.line(
        #         canvas,
        #         0,
        #         (pix_square_size * x, 0),
        #         (pix_square_size * x, self.window_size),
        #         width=3,
        #     )

        if self.render_mode == "human":
            # The following line copies our drawings from `canvas` to the visible window
            self.window.blit(canvas, canvas.get_rect())
            pygame.event.pump()
            pygame.display.update()

            # We need to ensure that human-rendering occurs at the predefined framerate.
            # The following line will automatically add a delay to
            # keep the framerate stable.
            self.clock.tick(self.metadata["render_fps"])
        else:  # rgb_array
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2)
            )

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()

    def states(self):
        states = [[x,y] for x in range(self.size) for y in range(self.size)]
        return np.array(states)

    def terminal_states(self):
        return np.array([[2, 3]])

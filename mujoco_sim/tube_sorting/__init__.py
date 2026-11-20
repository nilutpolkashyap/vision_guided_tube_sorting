from gymnasium.envs.registration import register

register(id='TubeSort-v0', entry_point='tube_sorting.env:TubeSortEnv')

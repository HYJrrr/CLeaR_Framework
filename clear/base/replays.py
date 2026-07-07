import numpy as np


def store2replay(strategy_name, samples_from_replay_num, most_recent_task_num, historical_datasets, task_asl_stamps, model_idx):

    if strategy_name == "random":
        random_start_idx = task_asl_stamps[model_idx][0]
        random_end_idx = task_asl_stamps[model_idx][-1]
        try:
            selected_indices = np.sort(np.random.choice(np.arange(random_start_idx, random_end_idx), samples_from_replay_num, replace=False))
        except:
            print(f'Only {random_end_idx - random_start_idx} samples for replay strategy are available, less than the required {samples_from_replay_num}.')
            selected_indices = np.arange(random_start_idx, random_end_idx)

    elif strategy_name == "recency":
        if len(task_asl_stamps[model_idx]) - 1 < most_recent_task_num:
            print(f'The given number of the most recently learned task ({most_recent_task_num}) is larger than the number of previously learned tasks ({len(task_asl_stamps[model_idx]) - 1}).')
            print(f'Replayed samples will be randomly selected from currently seen {len(task_asl_stamps[model_idx]) - 1} task(s), including the warmup data.')
            most_recent_task_num = len(task_asl_stamps[model_idx]) - 1

        recency_start_idx = task_asl_stamps[model_idx][-most_recent_task_num - 1]
        recency_end_idx = task_asl_stamps[model_idx][-1]

        try:
            selected_indices = np.sort(np.random.choice(np.arange(recency_start_idx, recency_end_idx), samples_from_replay_num, replace=False))
        except:
            print(f'Only {recency_end_idx - recency_start_idx} samples for replay strategy are available, less than the required {samples_from_replay_num}.')
            selected_indices = np.arange(recency_start_idx, recency_end_idx)

    elif strategy_name == "recency_decay":
        if len(task_asl_stamps[model_idx]) - 1 < most_recent_task_num:
            print(f'The given number of the most recently learned task ({most_recent_task_num}) is larger than the number of previously learned tasks ({len(task_asl_stamps[model_idx]) - 1}).')
            print(f'Replayed samples will be randomly selected from currently seen {len(task_asl_stamps[model_idx]) - 1} task(s), including the warmup data.')
            most_recent_task_num = len(task_asl_stamps[model_idx]) - 1

        selected_indices = []
        proportions = [(most_recent_task_num - task_idx) / np.sum(np.arange(1, most_recent_task_num + 1, 1)) for task_idx in range(most_recent_task_num)]
        sample_num_single_task = [int(samples_from_replay_num * p) for p in proportions]
        sample_num_single_task[0] += samples_from_replay_num - np.sum(sample_num_single_task)

        for task_idx in range(0, most_recent_task_num):
            recency_start_idx = task_asl_stamps[model_idx][-task_idx - 2]
            recency_end_idx = task_asl_stamps[model_idx][-task_idx - 1]
            selected_indices.append(np.random.choice(np.arange(recency_start_idx, recency_end_idx), sample_num_single_task[task_idx], replace=False))

        selected_indices = np.sort(np.concatenate(selected_indices))

    else:
        raise Exception('An unknown replay strategy is selected.')

    try:
        return historical_datasets[0][selected_indices], historical_datasets[model_idx][selected_indices]
    except:
        pass

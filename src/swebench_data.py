# swebench_data.py
import grain
import jax
import numpy as np

def load_swebench_instances():
    # Load your SWE-Bench instances, e.g., from a JSON file
    # Example format: [{'instance_id': '...', 'prompt': '...', 'repo_url': '...', 'commit_hash': '...', 'test_command': '...'}]
    # Placeholder data:
    return [
        {
            'instance_id': 'pytest-dev__pytest_7133',
            'prompt': 'The test suite in pytest is failing on windows, please fix.',
            'repo_url': 'https://github.com/pytest-dev/pytest.git',
            'commit_hash': 'aaaf7c35a331',
            'test_command': 'python -m pytest tests/test_example.py'
        },
        {
            'instance_id': 'django__django_4567',
            'prompt': 'Fix the admin interface bug in Django for model X.',
            'repo_url': 'https://github.com/django/django.git',
            'commit_hash': 'dummycommit',
            'test_command': './tests/runtests.py --settings=test_sqlite'
        },
    ]

def get_train_dataset():
    data = load_swebench_instances()

    def format_fn(item):
        return {
            "prompts": item['prompt'], # LLM input
            "instance_id": item['instance_id'], # Passed to reward func
            # Tunix seems to expect these keys based on the notebook
            "question": item['prompt'],
            "answer": "", # Not used in reward, but might be expected
        }

    # Create a grain.CustomMapDataset
    num_records = len(data)
    dataset = grain.CustomMapDataset(
        source=grain.IndexSampler(num_records, shard_options=grain.NoSharding()),
        load_fn=lambda index: format_fn(data[index])
    )

    # Add batching
    dataset = dataset.batch(1) # Batch size of 1 for now
    return dataset

if __name__ == '__main__':
    dataset = get_train_dataset()
    for batch in dataset:
        print(batch)

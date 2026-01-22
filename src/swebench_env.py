# swebench_env.py

def load_instance(instance_id):
    """Loads instance details. Placeholder implementation."""
    print(f"Loading instance details for: {instance_id}")
    # In a real implementation, this would fetch details from a file or database
    if instance_id == 'pytest-dev__pytest_7133':
        return {
            'instance_id': 'pytest-dev__pytest_7133',
            'prompt': 'The test suite in pytest is failing on windows, please fix.',
            'repo_url': 'https://github.com/pytest-dev/pytest.git',
            'commit_hash': 'aaaf7c35a331d6hp',
            'test_command': 'pytest tests/test_foo.py' # Example test command
        }
    elif instance_id == 'django__django_4567':
         return {
            'instance_id': 'django__django_4567',
            'prompt': 'Fix the admin interface bug in Django for model X.',
            'repo_url': 'https://github.com/django/django.git',
            'commit_hash': 'eff78aeff78a',
            'test_command': './tests/runtests.py --settings=test_sqlite tests.modeltests.test_app'
        }
    return None

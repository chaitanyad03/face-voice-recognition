import os
# Clean console: hide TF spam and oneDNN notices
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')

from src.unified_app import run_unified

if __name__ == '__main__':
    run_unified()

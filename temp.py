import os

def print_tree(path, prefix=""):
    items = sorted(os.listdir(path))
    for i, name in enumerate(items):
        full_path = os.path.join(path, name)
        connector = "└── " if i == len(items) - 1 else "├── "
        print(prefix + connector + name)

        if os.path.isdir(full_path):
            extension = "    " if i == len(items) - 1 else "│   "
            print_tree(full_path, prefix + extension)

folder_path = "./logs"
print(folder_path)
print_tree(folder_path)
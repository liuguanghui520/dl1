"""Compare identical input before and after registering the provided domain words."""
from lab import setup
from textlab.core import segment

if __name__ == "__main__":
    setup()
    text = "新能源汽车采用国产芯片"
    print("补充句", text)
    for after in (False, True):
        if after:
            segment.register_user_words()
        print("注册后" if after else "注册前")
        for mode, words in segment.compare_modes(text).items():
            print(f"{mode:10s}", " / ".join(words))

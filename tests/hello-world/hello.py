def say_hello(name: str):
    print('Hello ' + name.capitalize())


def test_function():
    say_hello('world')


if __name__ == '__main__':
    test_function()

class SampleClass:
    """
    SampleClass docstring
    """

    def __init__(self, parameter: str) -> None:
        self.parameter = parameter

    def print_parameter(self):
        """
        print_parameter docstring
        """
        return str(self)

    def __str__(self) -> str:
        return self.parameter

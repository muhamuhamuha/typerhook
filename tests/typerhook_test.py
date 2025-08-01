import pytest
from inspect import signature, Parameter
from unittest.mock import Mock, call

from typing import Annotated

from typerhook import merge_signatures, with_extra_parameters


class TestMergeSignatures:
    """Test the merge_signatures function."""

    def test_merge_empty_signatures(self):
        """Test merging two empty signatures."""
        def empty1(): pass
        def empty2(): pass
        
        result = merge_signatures(signature(empty1), signature(empty2))
        assert len(result.parameters) == 0

    def test_merge_no_overlap(self):
        """Test merging signatures with no parameter overlap."""
        def func1(a: int, b: str): pass
        def func2(c: float, d: bool): pass
        
        result = merge_signatures(signature(func1), signature(func2))
        
        param_names = list(result.parameters.keys())
        assert param_names == ['a', 'b', 'c', 'd']
        assert result.parameters['a'].annotation == int
        assert result.parameters['c'].annotation == float

    def test_merge_with_overlap_first_wins(self):
        """Test that first signature parameters win in case of name collision."""
        def func1(a: int, b: str): pass
        def func2(a: float, c: bool): pass
        
        result = merge_signatures(signature(func1), signature(func2))
        
        param_names = list(result.parameters.keys())
        assert param_names == ['a', 'b', 'c']
        assert result.parameters['a'].annotation == int  # First wins

    def test_merge_with_ellipsis_default(self):
        """Test that ellipsis defaults are replaced from second signature."""
        def func1(a: int, b=...): pass
        def func2(b: str = "default"): pass
        
        result = merge_signatures(signature(func1), signature(func2))
        
        assert result.parameters['b'].default == "default"

    def test_merge_with_empty_annotation(self):
        """Test that empty annotations are replaced from second signature."""
        def func1(a, b: str): pass
        def func2(a: int): pass
        
        result = merge_signatures(signature(func1), signature(func2))
        
        assert result.parameters['a'].annotation == int
        assert result.parameters['b'].annotation == str

    def test_merge_with_drop_parameter(self):
        """Test that dropped parameters are excluded."""
        def func1(a: int, b: str): pass
        def func2(c: float, d: bool): pass
        
        result = merge_signatures(signature(func1), signature(func2), drop=['d'])
        
        param_names = list(result.parameters.keys())
        assert param_names == ['a', 'b', 'c']
        assert 'd' not in result.parameters

    def test_merge_with_defaults(self):
        """Test merging with default values."""
        def func1(a: int, b: str = "hello"): pass
        def func2(c: float = 3.14): pass
        
        result = merge_signatures(signature(func1), signature(func2))
        
        assert result.parameters['b'].default == "hello"
        assert result.parameters['c'].default == 3.14


class TestWithExtraParameters:
    """Test the with_extra_parameters decorator."""

    def test_no_extra_parameters(self):
        """Test decorator with no extra parameters."""
        def extra_func(): pass
        
        mock_command = Mock(return_value="result")
        mock_command.__name__ = "test_command"
        
        @with_extra_parameters(extra_func)
        def command(): 
            return mock_command()
        
        result = command()
        assert result == "result"
        mock_command.assert_called_once_with()

    def test_single_parameter_command(self):
        """Test decorator with single parameter command (the problematic case)."""
        extra_mock = Mock()
        command_mock = Mock(return_value="result")
        
        def extra_func(debug: bool = False):
            extra_mock(debug=debug)
        
        @with_extra_parameters(extra_func)
        def command(ctx):
            return command_mock(ctx=ctx)
        
        # Test the call
        ctx_obj = Mock()
        result = command(ctx_obj, debug=True)
        
        assert result == "result"
        extra_mock.assert_called_once_with(debug=True)
        command_mock.assert_called_once_with(ctx=ctx_obj)

    def test_multiple_parameters(self):
        """Test decorator with multiple parameters."""
        extra_mock = Mock()
        command_mock = Mock(return_value="result")
        
        def extra_func(debug: bool = False, verbose: bool = True):
            extra_mock(debug=debug, verbose=verbose)
        
        @with_extra_parameters(extra_func)
        def command(ctx, name: str):
            return command_mock(ctx=ctx, name=name)
        
        ctx_obj = Mock()
        result = command(ctx_obj, "test", debug=True, verbose=False)
        
        assert result == "result"
        extra_mock.assert_called_once_with(debug=True, verbose=False)
        command_mock.assert_called_once_with(ctx=ctx_obj, name="test")

    def test_with_drop_parameters(self):
        """Test decorator with dropped parameters."""
        extra_mock = Mock()
        command_mock = Mock(return_value="result")
        
        def extra_func(debug: bool = False, drop_me: str = "dropped"):
            extra_mock(debug=debug)  # drop_me should not be passed
        
        @with_extra_parameters(extra_func, drop=['drop_me'])
        def command(ctx, name: str):
            return command_mock(ctx=ctx, name=name)
        
        ctx_obj = Mock()
        result = command(ctx_obj, "test", debug=True)
        
        assert result == "result"
        extra_mock.assert_called_once_with(debug=True)
        command_mock.assert_called_once_with(ctx=ctx_obj, name="test")

    def test_signature_preservation(self):
        """Test that the decorated function has the correct signature."""
        def extra_func(debug: bool = False, verbose: bool = True): pass
        
        @with_extra_parameters(extra_func)
        def command(ctx, name: str): pass
        
        sig = signature(command)
        param_names = list(sig.parameters.keys())
        
        # Should have parameters from both functions
        assert 'ctx' in param_names
        assert 'name' in param_names
        assert 'debug' in param_names
        assert 'verbose' in param_names

    def test_default_values_applied(self):
        """Test that default values are properly applied."""
        extra_mock = Mock()
        command_mock = Mock(return_value="result")
        
        def extra_func(debug: bool = False):
            extra_mock(debug=debug)
        
        @with_extra_parameters(extra_func)
        def command(ctx, name: str = "default"):
            return command_mock(ctx=ctx, name=name)
        
        ctx_obj = Mock()
        # Call without providing name parameter - should use default
        result = command(ctx_obj)
        
        assert result == "result"
        extra_mock.assert_called_once_with(debug=False)  # default debug value
        command_mock.assert_called_once_with(ctx=ctx_obj, name="default")  # default name value

    def test_ellipsis_parameter_replacement(self):
        """Test that ellipsis parameters are properly replaced."""
        extra_mock = Mock()
        command_mock = Mock(return_value="result")
        
        def extra_func(debug: bool = True):
            extra_mock(debug=debug)
        
        @with_extra_parameters(extra_func)
        def command(ctx, debug=...):  # Ellipsis should be replaced with True
            return command_mock(ctx=ctx, debug=debug)
        
        ctx_obj = Mock()
        result = command(ctx_obj)  # Don't provide debug, should use default from extra_func
        
        assert result == "result"
        extra_mock.assert_called_once_with(debug=True)
        command_mock.assert_called_once_with(ctx=ctx_obj, debug=True)

    def test_no_parameters_in_extra(self):
        """Test when extra function has no parameters after dropping."""
        command_mock = Mock(return_value="result")
        
        def extra_func(drop_me: str = "dropped"):
            pass  # This should not be called since all params are dropped
        
        @with_extra_parameters(extra_func, drop=['drop_me'])
        def command(ctx):
            return command_mock(ctx=ctx)
        
        ctx_obj = Mock()
        result = command(ctx_obj)
        
        assert result == "result"
        command_mock.assert_called_once_with(ctx=ctx_obj)

    def test_function_metadata_preserved(self):
        """Test that function metadata is preserved."""
        def extra_func(debug: bool = False): pass
        
        @with_extra_parameters(extra_func)
        def command(ctx):
            """Original docstring."""
            pass
        
        assert command.__name__ == "command"
        assert command.__doc__ == "Original docstring."


class TestIntegration:
    """Integration tests mimicking your actual use case."""

    def test_typer_like_context_scenario(self):
        """Test scenario similar to your Typer commands."""
        # Mock context object
        ctx = Mock()
        ctx.ensure_object = Mock()
        ctx.obj = {}
        
        def debug_params(ctx, debug: bool = False, drop: bool = False):
            ctx.ensure_object(dict)
            ctx.obj['debug'] = debug
            ctx.obj['drop'] = drop
        
        @with_extra_parameters(debug_params, drop=['drop'])
        def hello(ctx, name: str, debug=...):
            return f"hello {name}, debug={ctx.obj.get('debug', False)}"
        
        result = hello(ctx, name="world", debug=True)
        
        assert result == "hello world, debug=True"
        assert ctx.obj['debug'] == True
        assert 'drop' not in ctx.obj or ctx.obj.get('drop') == False

    def test_subcommand_single_context_parameter(self):
        """Test the specific case that was failing - subcommand with only context."""
        ctx = Mock()
        ctx.ensure_object = Mock()
        ctx.obj = {}
        
        def debug_params(ctx, debug: bool = False):
            ctx.ensure_object(dict)
            ctx.obj['debug'] = debug
        
        @with_extra_parameters(debug_params)
        def ohman(ctx):
            return f"ohman called, debug={ctx.obj.get('debug', False)}"
        
        # This should not raise "TypeError: 'Context' object is not iterable"
        result = ohman(ctx, debug=True)
        
        assert result == "ohman called, debug=True"
        assert ctx.obj['debug'] == True


if __name__ == "__main__":
    pytest.main([__file__])

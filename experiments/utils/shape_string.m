function value = shape_string(dimensions)
%SHAPE_STRING Stable table representation of a tensor shape.

value = string(strjoin(compose('%d', dimensions), 'x'));
end

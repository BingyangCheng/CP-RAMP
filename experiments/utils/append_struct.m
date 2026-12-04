function array = append_struct(array, value)
%APPEND_STRUCT Append to a possibly fieldless empty structure.

if isempty(array) && isempty(fieldnames(array))
    array = value;
else
    array(end + 1) = value;
end
end

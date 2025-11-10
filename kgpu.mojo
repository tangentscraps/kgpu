from python import Python, PythonObject


fn format_array(arr: PythonObject) raises -> String:
    """Format array with whole numbers printed without .0."""
    var py = Python.import_module("builtins")
    var py_list = arr.tolist()
    var result = String("[")
    for i in range(len(py_list)):
        if i > 0:
            result += ", "
        var val = py_list[i]
        var float_val = py.float(val).__float__()
        var int_val = Int(float_val)
        # Check if it's a whole number
        if float_val == Float64(int_val):
            result += String(int_val)
        else:
            result += String(float_val)
    result += "]"
    return result


fn main() raises:
    """Run the GPU-accelerated K-style array interpreter."""
    var py = Python.import_module("builtins")
    var torch = Python.import_module("torch")

    # Auto-detect best device
    var device: PythonObject
    var device_name: String

    if torch.cuda.is_available():
        device = torch.device("cuda")
        device_name = "CUDA (NVIDIA GPU)"
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        device_name = "Metal (Apple GPU)"
    else:
        device = torch.device("cpu")
        device_name = "CPU"

    print("K-GPU Array Interpreter")
    print("Device:", device_name)
    print("Type 'help' for commands, 'quit' to exit\n")

    var arrays = py.dict()

    while True:
        var line: String
        try:
            line = input("> ")
        except:
            print("\nGoodbye!")
            break

        if line == "quit" or line == "exit":
            print("Goodbye!")
            break

        if line == "help":
            print("""
K-style Array Language Commands:

  Assignment:
    a: !10              - Create array [0, 1, 2, ..., 9] on GPU
    A: !10              - Create array on CPU (UPPERCASE = CPU)
    a: 1.0 2.0 3.0      - Create array with values
    c: a + b            - Compute and assign: c = a + b
    a + b               - Compute and show result

  Operations (GPU-accelerated):
    a + b, a - b        - Addition, subtraction
    a * b, a / b        - Multiplication, division
    2 * !10             - Expressions with ranges

  Reductions (K-style):
    +/a                 - Sum all elements
    */a                 - Product of all elements
    &/a                 - Minimum value
    |/a                 - Maximum value

  Take (with repetition):
    5 # a               - Take first 5 elements of a (repeat if needed)
    5 # 1 0             - Create [1, 0, 1, 0, 1]
    5 # a + b           - Take first 5 of (a + b)
    c: 5 # 1 0          - Assign to c

  Inspection:
    a                   - Show array values
    #a                  - Get array length
    list                - List all arrays

  Device Convention:
    lowercase = GPU     - Arrays use GPU by default
    UPPERCASE = CPU     - Force CPU storage

  Other:
    help                - Show this help
    quit/exit           - Exit
""")
            continue

        if line == "list":
            if len(arrays) == 0:
                print("No arrays")
            else:
                print("Arrays:")
                for name in arrays:
                    var arr = arrays[name]
                    var size = py.int(arr.numel()).__int__()
                    print("  " + String(name) + " (size: " + String(size) +
                          ", device: " + String(arr.device) + ")")
            continue

        # Assignment: name: expression
        if ":" in line:
            var parts = line.split(":", 1)
            if len(parts) == 2:
                var name = String(parts[0]).strip()
                var expr = String(parts[1]).strip()

                # Choose device: UPPERCASE = CPU, lowercase = GPU
                var target_device = device
                if len(name) > 0:
                    var first_char = name[0]
                    if ord(first_char) >= ord("A") and ord(first_char) <= ord("Z"):
                        target_device = torch.device("cpu")

                # Array operations: c: a + b, c: a * b, etc.
                if "+" in expr:
                    var add_parts = expr.split("+")
                    if len(add_parts) == 2:
                        var left = String(add_parts[0]).strip()
                        var right = String(add_parts[1]).strip()
                        if left in arrays and right in arrays:
                            var arr_left = arrays[left].to(target_device)
                            var arr_right = arrays[right].to(target_device)
                            var result = arr_left + arr_right
                            arrays[name] = result
                            print("✓ " + name)
                            continue
                elif "-" in expr and not expr.startswith("-"):
                    var sub_parts = expr.split("-")
                    if len(sub_parts) == 2:
                        var left = String(sub_parts[0]).strip()
                        var right = String(sub_parts[1]).strip()
                        if left in arrays and right in arrays:
                            var arr_left = arrays[left].to(target_device)
                            var arr_right = arrays[right].to(target_device)
                            var result = arr_left - arr_right
                            arrays[name] = result
                            print("✓ " + name)
                            continue
                elif "*" in expr:
                    var mul_parts = expr.split("*")
                    if len(mul_parts) == 2:
                        var left = String(mul_parts[0]).strip()
                        var right = String(mul_parts[1]).strip()

                        # Array * array
                        if left in arrays and right in arrays:
                            var arr_left = arrays[left].to(target_device)
                            var arr_right = arrays[right].to(target_device)
                            var result = arr_left * arr_right
                            arrays[name] = result
                            print("✓ " + name)
                            continue
                        # !n * scalar or scalar * !n
                        elif left.startswith("!"):
                            var size_str = left[1:]
                            var size_int: Int
                            # Check if it's a variable reference
                            if size_str in arrays:
                                var var_arr = arrays[size_str]
                                var item_val = var_arr[0].item().__float__()
                                size_int = Int(item_val)
                            else:
                                size_int = atol(size_str)
                            var scalar = py.float(right)
                            var arr = torch.arange(size_int, dtype=torch.float32, device=target_device) * scalar
                            arrays[name] = arr
                            print("✓ " + name + "[" + String(size_int) + "]")
                            continue
                        elif right.startswith("!"):
                            var size_str = right[1:]
                            var size_int: Int
                            # Check if it's a variable reference
                            if size_str in arrays:
                                var var_arr = arrays[size_str]
                                var item_val = var_arr[0].item().__float__()
                                size_int = Int(item_val)
                            else:
                                size_int = atol(size_str)
                            var scalar = py.float(left)
                            var arr = torch.arange(size_int, dtype=torch.float32, device=target_device) * scalar
                            arrays[name] = arr
                            print("✓ " + name + "[" + String(size_int) + "]")
                            continue
                elif "/" in expr and not "/" == expr[0]:
                    var div_parts = expr.split("/")
                    if len(div_parts) == 2:
                        var left = String(div_parts[0]).strip()
                        var right = String(div_parts[1]).strip()
                        if left in arrays and right in arrays:
                            var arr_left = arrays[left].to(target_device)
                            var arr_right = arrays[right].to(target_device)
                            var result = arr_left / arr_right
                            arrays[name] = result
                            print("✓ " + name)
                            continue

                # Take with repetition: c: 5 # a or c: 5 # 1 0 or c: 5 # a + b
                if "#" in expr:
                    var hash_parts = expr.split("#")
                    if len(hash_parts) == 2:
                        var n_str = String(hash_parts[0]).strip()
                        var pattern_str = String(hash_parts[1]).strip()
                        var n = atol(n_str)

                        # Check if pattern is an expression like "a + b"
                        var expr_tokens = pattern_str.split()
                        if len(expr_tokens) == 3 and expr_tokens[0] in arrays and expr_tokens[2] in arrays:
                            var left_arr = arrays[expr_tokens[0]].to(target_device)
                            var right_arr = arrays[expr_tokens[2]].to(target_device)
                            var op = String(expr_tokens[1])

                            var expr_result: PythonObject
                            if op == "+":
                                expr_result = left_arr + right_arr
                            elif op == "-":
                                expr_result = left_arr - right_arr
                            elif op == "*":
                                expr_result = left_arr * right_arr
                            elif op == "/":
                                expr_result = left_arr / right_arr
                            else:
                                print("Unknown operator: " + op)
                                continue

                            var arr_len = py.int(expr_result.numel()).__int__()
                            var repeats = (n + arr_len - 1) // arr_len
                            var repeated = torch.tile(expr_result, [repeats])
                            var result = repeated[:n]
                            arrays[name] = result
                            print("✓ " + name)
                            continue

                        # Check if pattern is an array variable
                        if pattern_str in arrays:
                            var arr = arrays[pattern_str].to(target_device)
                            var arr_len = py.int(arr.numel()).__int__()
                            var repeats = (n + arr_len - 1) // arr_len
                            var repeated = torch.tile(arr, [repeats])
                            var result = repeated[:n]
                            arrays[name] = result
                            print("✓ " + name)
                            continue

                        # Otherwise parse as space-separated values
                        var value_tokens = pattern_str.split()
                        if len(value_tokens) > 0:
                            var py_list = py.list()
                            for i in range(len(value_tokens)):
                                py_list.append(py.float(value_tokens[i]))
                            var pattern = torch.tensor(py_list, dtype=torch.float32, device=target_device)
                            var pattern_len = len(py_list)
                            var repeats = (n + pattern_len - 1) // pattern_len
                            var repeated = torch.tile(pattern, [repeats])
                            var result = repeated[:n]
                            arrays[name] = result
                            print("✓ " + name)
                            continue

                # Range: a: !10 or a: !K (variable reference) or a: !(K: 1000)
                if expr.startswith("!"):
                    var size_str = expr[1:].strip()
                    var size_int: Int = 0

                    # Check for inline assignment: !(K: 1000)
                    if ":" in size_str:
                        var assign_parts = size_str.split(":", 1)
                        if len(assign_parts) == 2:
                            var var_name = String(assign_parts[0]).strip()
                            var var_value = py.float(String(assign_parts[1]).strip())
                            # Create single-element array for the variable
                            var var_arr = torch.tensor([var_value], dtype=torch.float32, device=target_device)
                            arrays[var_name] = var_arr
                            size_int = Int(var_value.__float__())
                    # Check if it's a variable reference
                    elif size_str in arrays:
                        var var_arr = arrays[size_str]
                        var item_val = var_arr[0].item().__float__()
                        size_int = Int(item_val)
                    else:
                        size_int = atol(size_str)

                    var arr = torch.arange(size_int, dtype=torch.float32, device=target_device)
                    arrays[name] = arr
                    print("✓ " + name + "[0.." + String(size_int-1) + "]")
                    continue

                # Value list: a: 1 2 3
                var value_tokens = expr.split()
                if len(value_tokens) > 0:
                    var py_list = py.list()
                    for i in range(len(value_tokens)):
                        py_list.append(py.float(value_tokens[i]))
                    var arr = torch.tensor(py_list, dtype=torch.float32, device=target_device)
                    arrays[name] = arr
                    print("✓ " + name + "[" + String(len(value_tokens)) + "]")
                    continue

        var tokens = line.split()
        if len(tokens) == 0:
            continue

        var cmd = String(tokens[0])

        # Reduction: +/a, */a, etc.
        if len(tokens) == 1 and "/" in cmd:
            var parts = cmd.split("/")
            if len(parts) == 2:
                var op = String(parts[0])
                var arr_name = String(parts[1])

                if arr_name in arrays:
                    var arr = arrays[arr_name]
                    var result: PythonObject

                    if op == "+":
                        result = torch.sum(arr)
                    elif op == "*":
                        result = torch.prod(arr)
                    elif op == "&":
                        result = torch.min(arr)
                    elif op == "|":
                        result = torch.max(arr)
                    else:
                        print("Unknown reduction: " + op + "/")
                        continue

                    # Get scalar value
                    var scalar_val = result.item().__float__()
                    var int_val = Int(scalar_val)
                    if scalar_val == Float64(int_val):
                        print(int_val)
                    else:
                        print(scalar_val)
                    continue

        # Standalone expression: a + b (compute and show)
        if len(tokens) == 3:
            var left = tokens[0]
            var op = String(tokens[1])
            var right = tokens[2]

            if left in arrays and right in arrays:
                # Move both to same device (prefer GPU)
                var arr_left = arrays[left]
                var arr_right = arrays[right]
                var left_dev = String(arr_left.device)
                var right_dev = String(arr_right.device)

                if left_dev != right_dev:
                    # Move to GPU if either is on GPU, otherwise CPU
                    if "mps" in left_dev or "cuda" in left_dev:
                        arr_right = arr_right.to(arr_left.device)
                    else:
                        arr_left = arr_left.to(arr_right.device)

                var result: PythonObject
                if op == "+":
                    result = arr_left + arr_right
                elif op == "-":
                    result = arr_left - arr_right
                elif op == "*":
                    result = arr_left * arr_right
                elif op == "/":
                    result = arr_left / arr_right
                else:
                    print("Unknown operator: " + op)
                    continue

                var cpu_result = result.cpu()
                print(format_array(cpu_result))
                continue

            # Take with repetition: n # array
            if op == "#" and right in arrays:
                try:
                    var n = atol(left)
                    var arr = arrays[right]
                    var arr_len = py.int(arr.numel()).__int__()
                    # Calculate how many times to repeat to get at least n elements
                    var repeats = (n + arr_len - 1) // arr_len  # Ceiling division
                    var repeated = torch.tile(arr, [repeats])
                    # Take exactly n elements
                    var result = repeated[:n]
                    var cpu_result = result.cpu()
                    print(format_array(cpu_result))
                    continue
                except:
                    print("Error: invalid take syntax")
                    continue

        # Take with repetition: handle 5 # a + b or 5 # 1 0 (more than 3 tokens)
        if len(tokens) > 3 and String(tokens[1]) == "#":
            try:
                var n = atol(tokens[0])

                # Check if it's an expression like: 5 # a + b
                if len(tokens) == 5 and tokens[2] in arrays and tokens[4] in arrays:
                    var left_arr = arrays[tokens[2]]
                    var right_arr = arrays[tokens[4]]
                    var op = String(tokens[3])

                    # Compute the expression
                    var expr_result: PythonObject
                    if op == "+":
                        expr_result = left_arr + right_arr
                    elif op == "-":
                        expr_result = left_arr - right_arr
                    elif op == "*":
                        expr_result = left_arr * right_arr
                    elif op == "/":
                        expr_result = left_arr / right_arr
                    else:
                        print("Unknown operator: " + op)
                        continue

                    # Apply take with repetition
                    var arr_len = py.int(expr_result.numel()).__int__()
                    var repeats = (n + arr_len - 1) // arr_len
                    var repeated = torch.tile(expr_result, [repeats])
                    var result = repeated[:n]
                    var cpu_result = result.cpu()
                    print(format_array(cpu_result))
                    continue

                # Otherwise treat as values: 5 # 1 0
                var py_list = py.list()
                for i in range(2, len(tokens)):
                    py_list.append(py.float(tokens[i]))
                var pattern = torch.tensor(py_list, dtype=torch.float32, device=device)
                var pattern_len = len(py_list)
                var repeats = (n + pattern_len - 1) // pattern_len
                var repeated = torch.tile(pattern, [repeats])
                var result = repeated[:n]
                var cpu_result = result.cpu()
                print(format_array(cpu_result))
                continue
            except:
                print("Error: invalid take syntax")
                continue

        # Length: #a
        if len(tokens) == 1 and cmd.startswith("#"):
            var arr_name = cmd[1:]
            if arr_name in arrays:
                var arr = arrays[arr_name]
                var size = py.int(arr.numel()).__int__()
                print(size)
                continue
            else:
                print("Error: '" + arr_name + "' not found")
                continue

        # Print: a
        if len(tokens) == 1 and cmd in arrays:
            var arr = arrays[cmd]
            var cpu_arr = arr.cpu()
            print(cmd + " = " + format_array(cpu_arr))
            continue

        # Operations
        if cmd == "add":
            if len(tokens) != 4:
                print("Usage: add <result> <a> <b>")
                continue
            var result_name = tokens[1]
            var a_name = tokens[2]
            var b_name = tokens[3]
            if a_name not in arrays or b_name not in arrays:
                print("Error: array not found")
                continue
            var a = arrays[a_name]
            var b = arrays[b_name]
            var result = a + b
            arrays[result_name] = result
            print("✓ " + String(result_name))

        elif cmd == "mul":
            if len(tokens) != 4:
                print("Usage: mul <result> <a> <b>")
                continue
            var result_name = tokens[1]
            var a_name = tokens[2]
            var b_name = tokens[3]
            if a_name not in arrays or b_name not in arrays:
                print("Error: array not found")
                continue
            var a = arrays[a_name]
            var b = arrays[b_name]
            var result = a * b
            arrays[result_name] = result
            print("✓ " + String(result_name))

        elif cmd == "scale":
            if len(tokens) != 4:
                print("Usage: scale <result> <array> <scalar>")
                continue
            var result_name = tokens[1]
            var a_name = tokens[2]
            var scalar = py.float(tokens[3])
            if a_name not in arrays:
                print("Error: array not found")
                continue
            var a = arrays[a_name]
            var result = a * scalar
            arrays[result_name] = result
            print("✓ " + String(result_name))

        elif cmd == "print":
            if len(tokens) != 2:
                print("Usage: print <name>")
                continue
            var name = tokens[1]
            if name not in arrays:
                print("Error: '" + String(name) + "' not found")
                continue
            var arr = arrays[name]
            var cpu_arr = arr.cpu()
            print(String(name) + " = " + format_array(cpu_arr))

        else:
            print("Unknown: '" + cmd + "' (type 'help')")

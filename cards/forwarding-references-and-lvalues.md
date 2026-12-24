# Card: Forwarding References & Lvalues

## The pattern

```cpp
template <class F>
Tensor map(F &&fn) const {
  Tensor out(rows_, cols_);
  for (std::size_t i = 0; i < data_.size(); ++i)
    out.data_[i] = fn(data_[i]);
  return out;
}
```

`F &&` in a **template parameter** is a *forwarding reference*, not just an rvalue reference.
It accepts both lvalues and temporaries without copying the callable.

## Lvalue vs rvalue

```cpp
auto relu = [](nn::Scalar x) { return x > 0 ? x : 0; };

t.map(relu);                          // lvalue
t.map([](nn::Scalar x) { return x; }); // rvalue (temporary lambda)
```

| Call | Deduced `F` | Type of `fn` |
|---|---|---|
| `t.map(relu)` | `Closure &` | `Closure &` (reference collapsing) |
| `t.map(lambda)` | `Closure` | `Closure &&` |

Both bind directly to the same function template specialization pattern; no copy is required.

## Header rule

Templates must be **defined in the header** where callers can see them.
The compiler needs the body to instantiate `map` for each lambda's unique type.

- `map` in `tensor.hpp` → works for any lambda
- `map` body in `tensor.cpp` → caller can't instantiate it → compile/link error

## Why templates beat `std::function`

- `template <class F>` → `fn(x)` is resolved at compile time and can be **inlined**;
  the loop optimizer can vectorize it.
- `std::function<Scalar(Scalar)>` → type erasure + indirect call per element.

## Inside the body

- `fn` is a named parameter, so inside `map` it is an **lvalue**; call it normally
  with `fn(x)`.
- Forward only when passing it on: `std::forward<F>(fn)(x)` preserves value category.
- `map` is `const`, so it cannot mutate `*this`, but it can create and return a
  new local `Tensor out`.
- A member function can access private members of **any** instance of its class,
  which is why `out.data_[i]` is legal.
- Each lambda expression has a **unique unnamed type**, even if two lambdas have
  identical bodies.

## Quick check

1. For `t.map(relu)` (lvalue), what is `F`?
2. Why does `map` have to be defined in `tensor.hpp`?
3. Why is `template <class F>` faster than `std::function<Scalar(Scalar)>`?

<details>
<summary>Answers</summary>

1. `F` is deduced as `ClosureType &`, and `F &&` collapses to `ClosureType &`.
2. The compiler must see the definition to instantiate one specialization per
   callable type at the call site.
3. The lambda call is statically resolved and inlinable; `std::function` uses
   runtime type erasure and an indirect call.

</details>

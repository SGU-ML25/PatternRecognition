"""File ví dụ cho \lstinputlisting: chèn cả file mã nguồn vào báo cáo."""


def fibonacci(n: int) -> list[int]:
    # Trả về n số Fibonacci đầu tiên
    day = [0, 1]
    while len(day) < n:
        day.append(day[-1] + day[-2])
    return day[:n]


if __name__ == "__main__":
    print(fibonacci(10))

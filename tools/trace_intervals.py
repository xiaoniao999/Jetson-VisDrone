"""Half-open timeline intervals: merge overlap before attributing device time."""


def merged(intervals, bounds=None):
    rows = []
    for begin, end in intervals:
        if bounds:
            begin, end = max(begin, bounds[0]), min(end, bounds[1])
        if end > begin:
            rows.append((begin, end))
    result = []
    for begin, end in sorted(rows):
        if result and begin <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((begin, end))
    return result


def duration(intervals, bounds=None):
    return sum(end - begin for begin, end in merged(intervals, bounds))


def overlap(left, right):
    # Both inputs may contain overlap internally (e.g. four JPEG workers).
    left, right = merged(left), merged(right)
    i = j = total = 0
    while i < len(left) and j < len(right):
        total += max(0, min(left[i][1], right[j][1]) - max(left[i][0], right[j][0]))
        if left[i][1] <= right[j][1]:
            i += 1
        else:
            j += 1
    return total

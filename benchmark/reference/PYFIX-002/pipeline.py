def moving_total(values, width=2):
    return [sum(values[i:i+width]) for i in range(len(values)-width+1)]

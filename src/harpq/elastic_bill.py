"""Immutable warm-row fixed graph bill as a function of authenticated RAM retention."""


def bill(n,count):
    if (type(n)!=int or type(count)!=int or not 0<=n<=400490496 or not 0<=count<=29
            or (n==0)!=(count==0)):
        raise ValueError('invalid retained inventory')
    return 23234347008+8*(400490496-n),5888+8*(29-count),26438270976

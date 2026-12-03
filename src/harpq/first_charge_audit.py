"""Validate the location of the measured boundary without trusting phase labels alone."""


def check_read(before,after):
    calls,paid=before['common']
    if (before['ram']!=0 or after['ram']!=0 or before['gpu']<=0 or before['gate']!=after['gate']
            or before['gpu']!=after['gpu'] or after['common'] != [calls+1,paid+33030144]):
        raise ValueError('not a single pre-admission common extent')

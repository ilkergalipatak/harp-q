"""Request-local cost of exchanging whole host extents for immutable terminal groups."""
def exchange_bill(donor_sizes, selected, hit_counts):
    unit=983040
    if (type(selected)!=int or selected<=0 or not donor_sizes or
            any(type(n)!=int or n<=0 for n in donor_sizes) or sum(donor_sizes)!=selected*unit):
        raise ValueError('not an exactly funded exchange')
    if len(hit_counts)!=9 or hit_counts[0]!=0 or any(type(x)!=int or not 0<=x<=selected for x in hit_counts):
        raise ValueError('invalid cold fill or terminal hits')
    paid=selected*unit;added=8*paid;saved=sum(hit_counts)*unit
    return dict(paid=paid,added_B=added,saved_B=saved,net_B=added-saved,
                net_calls=8*len(donor_sizes)-sum(hit_counts))

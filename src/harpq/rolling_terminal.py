"""Fixed-service opportunity for one legally eligible terminal and the next group's parents."""
def cover(rows, layers, per_layer):
    if layers<=0 or per_layer<2 or len(rows)!=layers*per_layer:
        raise ValueError('incomplete layer schedule')
    count=total=0
    for i,(row,service,parent) in enumerate(rows):
        if row!=8*i or parent<=0 or service<0 or (i//per_layer)%2 and service:
            raise ValueError('invalid group order or terminal service')
        if service and (i+1)%per_layer:
            count+=1;total+=min(service,rows[i+1][2])
    return count,total

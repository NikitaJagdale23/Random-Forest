
def binary_cleanup(data):
    data = data.copy()

    # Fix spelling mistakes
    if 'Gender' in data.columns:
        data['Gender'] = data['Gender'].replace('Fe Male', 'Female')

    if 'MaritalStatus' in data.columns:
        data['MaritalStatus'] = data['MaritalStatus'].replace('Single', 'Unmarried')

    # Drop CustomerID ONLY if exists
    if 'CustomerID' in data.columns:
        data = data.drop(columns=['CustomerID'])

    return data
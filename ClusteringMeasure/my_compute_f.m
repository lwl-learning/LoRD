function [f, p, r] = my_compute_f(T, H)
assert(length(T) == length(H));

% Compute numT (the number of pairs for all T(i) = T(j) and i < j)
[~, ~, uT] = unique(T);
countsT = accumarray(uT, 1);                % Count the frequency of each unique value
numT = sum(countsT .* (countsT - 1)) / 2;   % Combination formula C(k, 2)

% Calculate numH (the number of pairs for all H(i) = H(j) and i < j)
[~, ~, uH] = unique(H);
countsH = accumarray(uH, 1);
numH = sum(countsH .* (countsH - 1)) / 2;

% Calculate numI (the number of pairs that satisfies both T(i) = T(j) and H(i) = H(j))
[~, ~, uI] = unique([T(:), H(:)], 'rows');
countsI = accumarray(uI, 1);
numI = sum(countsI .* (countsI - 1)) / 2;

if numH > 0, p = numI / numH; else, p = 1; end
if numT > 0, r = numI / numT; else, r = 1; end
if (p + r) == 0, f = 0; else, f = 2 * p * r / (p + r); end
end

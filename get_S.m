function S = get_S(X)

n = size(X, 2);                                     % number of samples
k = floor(log2(n)) + 1;                             % k-NN graph

% idx(i, k) represents the k-th nearest neighbor of the i-th sample
% idx(i, 1) represents the i-th sample itself
% d(i, k) is the Euclidean distance between X(:, i) and X(:, idx(i, k))
[idx, D] = knnsearch(X', X', 'K', k + 1);           % knnsearch will include the sample itself
[idx, D] = deal(idx(:, 2:end), D(:, 2:end));        % remove the sample itself（remove diagonal）

% calculate the value of similarity matrix：S(rows(i), cols(i)) = values(i)
% The method is refers "Zelnik-Manor, L., & Perona, P. (2004). Self-Tuning Spectral Clustering. NIPS."
% sigma(i) is set to be Euclidean distance between X(:, i) and its 7-th neighbor
[rows, cols] = deal(repelem((1:n)', k, 1), reshape(idx', n * k, 1));
[~, d] = knnsearch(X', X', 'K', 8);
sigma = d(:, end);
values = exp(-(D .^ 2) ./ (sigma .* sigma(idx)))';  % D(i, j) ^ 2 / (sigma(i) * sigma(idx(i, j)))

S = sparse(rows, cols, double(values(:)), n, n);    % S(rows(i), cols(i)) = values(i)
S = max(S, S');                                     % transport to symmetric matrix
end
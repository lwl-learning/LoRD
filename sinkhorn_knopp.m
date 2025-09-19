% --- The modified Sinkhorn-Knopp algorithm to normalize U onto \Omega(\mu)
function [V, l, r] = sinkhorn_knopp(V, mu, opts)
[maxIter, tol] = deal(opts.s_max, opts.delta_s);

V = max(V .* mu', 1e-20);   % make it positive
[n, mu2] = deal(size(V, 1), mu .* mu);

l = ones(n, 1);
for iter = 1:maxIter
    r = mu2 ./ (V' * l);
    l = (1 ./ (V * r)) / n;

    % check termination condition
    if max(abs((V' * l) .* r - mu2)) <= tol && max(abs((V * r) .* l - 1 / n)) <= tol, break; end
end
V = (l .* V .* r') ./ mu';
end